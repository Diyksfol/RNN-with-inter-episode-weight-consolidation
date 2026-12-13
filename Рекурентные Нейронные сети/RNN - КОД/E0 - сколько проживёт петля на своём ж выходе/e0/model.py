"""
RWKV-7 "Goose" (x070): модель, ядро WKV, LoRA.

Откуда что взято:
  * определения RWKV_Tmix_x070 / RWKV_CMix_x070 / Block перенесены из
    BlinkDL/RWKV-LM, RWKV-v7/rwkv_v7_demo.py (скачано 09-08-2026);
  * пошаговый (RNN) вариант тех же формул перенесён из
    RWKV-v7/rwkv_v7_demo_rnn.py и переписан на пакет (batch);
  * запасная реализация ядра на чистом torch - авторская из того же
    rwkv_v7_demo.py (ветка USE_CUDA_KERNEL = False).

Ничего в формулах не придумано: расхождение с авторским кодом означало бы,
что мы дообучаем не ту модель, чьи веса загрузили.

Отличия от демо, сделанные намеренно:
  * не torch.jit.ScriptModule, а обычный nn.Module - иначе не вставить LoRA;
  * размеры (n_layer, n_embd, головы, размерности внутренних LoRA автора)
    выводятся из самого чекпойнта, а не задаются константами. Это снимает
    целый класс ошибок при переходе 0.1B -> 0.4B;
  * ядро WKV берётся в fp32-варианте, потому что на T4 нет bf16.
"""
import contextlib
import math
import os
import tempfile
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

from .wkv7_src import WKV7_CUDA_FP32, WKV7_OP_FP32

CHUNK_LEN = 16
_KERNEL_STATE = {"loaded": False, "ok": False, "head_size": None}


# ====================================================================== ядро

def _op_registered() -> bool:
    """Уже ли зарегистрирована операция в этом процессе.

    Повторная загрузка одной и той же .so в один процесс роняет
    регистрацию операции. А в блокноте перезапуск ячейки с перезагрузкой
    модулей - обычное дело, и состояние в переменной модуля при этом
    обнуляется, хотя сама операция никуда не делась.
    """
    try:
        return hasattr(torch.ops.wind_backstepping, "forward")
    except Exception:  # noqa: BLE001
        return False


def try_load_cuda_kernel(head_size: int, verbose: bool = True) -> bool:
    """Собирает ядро CUDA. Возвращает True, если получилось.

    Об успехе и о провале сообщает ВСЕГДА. Молчаливого перехода на
    медленный запасной путь быть не должно: он в разы дороже, и заметить
    его по числам нельзя, только по времени цикла.

    Провал НЕ запоминается: следующий вызов попробует снова. Запоминается
    только успех.
    """
    if _KERNEL_STATE["ok"] and _KERNEL_STATE["head_size"] == head_size:
        if verbose:
            print("[kernel] ядро CUDA уже загружено")
        return True
    if _op_registered():
        _KERNEL_STATE.update(loaded=True, ok=True, head_size=head_size)
        if verbose:
            print("[kernel] операция уже зарегистрирована в этом процессе, "
                  "сборка не нужна")
        return True
    if not torch.cuda.is_available():
        if verbose:
            print("[kernel] видеокарты нет, ядро CUDA не нужно")
        return False
    d = os.path.join(tempfile.gettempdir(), f"wkv7_fp32_{head_size}")
    marker = os.path.join(d, ".building")
    if os.path.exists(marker):
        # Прошлая сборка не доведена до конца (ячейку прервали). Остатки ninja
        # заставляют torch думать, что пересобирать нечего, и он падает на
        # загрузке несуществующей библиотеки. Убираем сразу, не дожидаясь сбоя.
        import shutil
        shutil.rmtree(d, ignore_errors=True)
        if verbose:
            print("[kernel] прошлая сборка была прервана, начинаю заново")
    # Вторая попытка со стиранием папки сборки. Так лечится случай, когда от
    # прошлой сессии остались служебные файлы ninja, а самой библиотеки уже нет:
    # torch тогда решает, что пересобирать нечего, и падает на загрузке
    # несуществующего .so.
    for attempt in (1, 2):
        try:
            from torch.utils.cpp_extension import load
            if attempt == 2:
                import shutil
                shutil.rmtree(d, ignore_errors=True)
                if verbose:
                    print("[kernel] стираю папку сборки и пробую заново")
            os.makedirs(d, exist_ok=True)
            open(os.path.join(d, ".building"), "w").close()
            cu = os.path.join(d, "wkv7_cuda_fp32.cu")
            cpp = os.path.join(d, "wkv7_op_fp32.cpp")
            with open(cu, "w") as f:
                f.write(WKV7_CUDA_FP32)
            with open(cpp, "w") as f:
                f.write(WKV7_OP_FP32)
            flags = ["-res-usage", f"-D_C_={head_size}", f"-D_CHUNK_LEN_={CHUNK_LEN}",
                     "--use_fast_math", "-O3", "-Xptxas -O3",
                     "--extra-device-vectorization"]
            load(name="wind_backstepping", sources=[cu, cpp], is_python_module=False,
                 verbose=verbose, extra_cuda_cflags=flags, build_directory=d)
            _KERNEL_STATE.update(loaded=True, ok=True, head_size=head_size)
            try:
                os.remove(os.path.join(d, ".building"))
            except OSError:
                pass
            if verbose:
                print("[kernel] ядро CUDA собрано и загружено")
            return True
        except Exception as e:  # noqa: BLE001
            if attempt == 1:
                if verbose:
                    print(f"[kernel] первая попытка не удалась: {type(e).__name__}: {e}")
                continue
            _KERNEL_STATE.update(loaded=True, ok=False, head_size=head_size)
            if verbose:
                import traceback
                print("[kernel] СБОРКА ЯДРА CUDA НЕ УДАЛАСЬ:")
                traceback.print_exc()
                print(f"[kernel] причина: {type(e).__name__}: {e}")
            return False


class _WindBackstepping(torch.autograd.Function):
    """Обёртка авторского ядра. Всё внутри fp32, как требует этот вариант ядра."""

    @staticmethod
    def forward(ctx, w, q, k, v, z, b):
        B, T, H, C = w.shape
        assert T % CHUNK_LEN == 0, f"T={T} должно делиться на {CHUNK_LEN}"
        assert all(i.dtype == torch.float32 for i in [w, q, k, v, z, b])
        assert all(i.is_contiguous() for i in [w, q, k, v, z, b])
        y = torch.empty_like(v)
        s = torch.empty(B, H, T // CHUNK_LEN, C, C, dtype=torch.float32, device=w.device)
        sa = torch.empty(B, T, H, C, dtype=torch.float32, device=w.device)
        torch.ops.wind_backstepping.forward(w, q, k, v, z, b, y, s, sa)
        ctx.save_for_backward(w, q, k, v, z, b, s, sa)
        return y

    @staticmethod
    def backward(ctx, dy):
        dy = dy.contiguous().float()
        w, q, k, v, z, b, s, sa = ctx.saved_tensors
        dw, dq, dk, dv, dz, db = [torch.empty_like(x) for x in [w, q, k, v, z, b]]
        torch.ops.wind_backstepping.backward(w, q, k, v, z, b, dy, s, sa,
                                             dw, dq, dk, dv, dz, db)
        return dw, dq, dk, dv, dz, db


def _wkv7_torch_chunk(r, w, k, v, a, b, state):
    """Авторская запасная реализация (rwkv_v7_demo.py, ветка без ядра),
    дополненная переносом состояния между кусками."""
    B, T, H, N = r.shape
    out = torch.zeros((B, T, H, N), device=r.device, dtype=torch.float32)
    wd = torch.exp(-torch.exp(w))
    for t in range(T):
        kk = k[:, t, :].view(B, H, 1, N)
        rr = r[:, t, :].view(B, H, N, 1)
        vv = v[:, t, :].view(B, H, N, 1)
        aa = a[:, t, :].view(B, H, N, 1)
        bb = b[:, t, :].view(B, H, 1, N)
        state = state * wd[:, t, :, None, :] + state @ aa @ bb + vv @ kk
        out[:, t, :] = (state @ rr).view(B, H, N)
    return out, state


def wkv7_op(r, w, k, v, a, b, head_size: int, use_cuda: bool, chunk: int = 64):
    """r,w,k,v,a,b: [B, T, C]. Возвращает [B, T, C]."""
    B, T, C = r.shape
    H = C // head_size
    r, w, k, v, a, b = [x.view(B, T, H, head_size).float().contiguous()
                        for x in (r, w, k, v, a, b)]
    if use_cuda:
        y = _WindBackstepping.apply(w, r, k, v, a, b)
        return y.view(B, T, C)
    # запасной путь: по кускам, с пересчётом при обратном проходе
    state = torch.zeros((B, H, head_size, head_size), device=r.device, dtype=torch.float32)
    outs = []
    for s in range(0, T, chunk):
        e = min(s + chunk, T)
        if torch.is_grad_enabled():
            o, state = torch.utils.checkpoint.checkpoint(
                _wkv7_torch_chunk, r[:, s:e], w[:, s:e], k[:, s:e], v[:, s:e],
                a[:, s:e], b[:, s:e], state, use_reentrant=False)
        else:
            o, state = _wkv7_torch_chunk(r[:, s:e], w[:, s:e], k[:, s:e],
                                         v[:, s:e], a[:, s:e], b[:, s:e], state)
        outs.append(o)
    return torch.cat(outs, dim=1).view(B, T, C)


# ====================================================================== LoRA

class LoRALinear(nn.Module):
    """nn.Linear с замороженным базовым весом и обучаемыми добавками.

    Добавка может быть не одна. Режим `grow` раз в N циклов замораживает
    текущую и заводит новую пустую: так новое знание не переписывает старое
    внутри самих параметров. Имена первой добавки оставлены прежними
    (lora_A / lora_B), поэтому состояние, сохранённое до появления этой
    возможности, читается как раньше.
    """

    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.ranks = [rank]
        self.alphas = [alpha]
        self.lora_A = nn.Parameter(torch.zeros(rank, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        # B нулевой => на нулевом цикле адаптер точно не меняет модель

    @staticmethod
    def names(i: int):
        return ("lora_A", "lora_B") if i == 0 else (f"lora_A_{i}", f"lora_B_{i}")

    @property
    def n_experts(self) -> int:
        return len(self.ranks)

    def add_expert(self, rank: int, alpha: float) -> None:
        i = len(self.ranks)
        for j in range(i):
            na, nb = self.names(j)
            getattr(self, na).requires_grad_(False)
            getattr(self, nb).requires_grad_(False)
        na, nb = self.names(i)
        a = nn.Parameter(torch.zeros(rank, self.base.in_features,
                                     device=self.lora_A.device, dtype=self.lora_A.dtype))
        b = nn.Parameter(torch.zeros(self.base.out_features, rank,
                                     device=self.lora_A.device, dtype=self.lora_A.dtype))
        nn.init.kaiming_uniform_(a, a=math.sqrt(5))
        self.register_parameter(na, a)
        self.register_parameter(nb, b)
        self.ranks.append(rank)
        self.alphas.append(alpha)

    def set_first_rank(self, rank: int) -> None:
        """Пересоздаёт первую добавку с другим рангом.

        Нужно режиму grow: чтобы сравнение с anchor50 не выродилось в
        "больше параметров лучше", суммарный бюджет добавок держим
        сопоставимым с одиночной добавкой ранга lora_rank.
        """
        if self.ranks[0] == rank:
            return
        dev, dt = self.lora_A.device, self.lora_A.dtype
        a = nn.Parameter(torch.zeros(rank, self.base.in_features, device=dev, dtype=dt))
        b = nn.Parameter(torch.zeros(self.base.out_features, rank, device=dev, dtype=dt))
        nn.init.kaiming_uniform_(a, a=math.sqrt(5))
        self._parameters["lora_A"] = a
        self._parameters["lora_B"] = b
        self.ranks[0] = rank

    def keep_only_first(self) -> None:
        for i in range(1, len(self.ranks)):
            for n in self.names(i):
                if n in self._parameters:
                    del self._parameters[n]
        self.ranks = self.ranks[:1]
        self.alphas = self.alphas[:1]
        self.lora_A.requires_grad_(True)
        self.lora_B.requires_grad_(True)

    def forward(self, x):
        y = self.base(x)
        for i, (r, al) in enumerate(zip(self.ranks, self.alphas)):
            na, nb = self.names(i)
            y = y + F.linear(F.linear(x, getattr(self, na)), getattr(self, nb)) * (al / r)
        return y


def inject_lora(model: nn.Module, targets, rank: int, alpha: float) -> int:
    """Заменяет указанные nn.Linear на LoRALinear. Возвращает число замен."""
    n = 0
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if not isinstance(child, nn.Linear):
                continue
            full = f"{name}.{child_name}" if name else child_name
            if any(full.endswith(t) for t in targets):
                setattr(module, child_name, LoRALinear(child, rank, alpha))
                n += 1
    return n


def lora_modules(model: nn.Module):
    return [m for m in model.modules() if isinstance(m, LoRALinear)]


def n_experts(model: nn.Module) -> int:
    mods = lora_modules(model)
    return mods[0].n_experts if mods else 0


def add_expert(model: nn.Module, rank: int, alpha: float) -> int:
    for m in lora_modules(model):
        m.add_expert(rank, alpha)
    return n_experts(model)


def set_experts(model: nn.Module, count: int, rank: int, alpha: float) -> None:
    """Приводит модель к нужному числу добавок. Нужно перед чтением состояния:
    иначе параметров в модели меньше, чем в сохранённом файле."""
    for m in lora_modules(model):
        m.keep_only_first()
    for _ in range(max(count - 1, 0)):
        for m in lora_modules(model):
            m.add_expert(rank, alpha)


def set_base_rank(model: nn.Module, rank: int) -> None:
    for m in lora_modules(model):
        m.set_first_rank(rank)


def lora_state_dict(model: nn.Module):
    return {k: v for k, v in model.state_dict().items() if "lora_" in k}


def load_lora_state_dict(model: nn.Module, sd):
    missing = model.load_state_dict(sd, strict=False)
    return missing


@contextlib.contextmanager
def teacher_weights(model: nn.Module, snapshot):
    """Временно подменяет добавки на снимок: модель становится "учителем".

    Использовать только под no_grad. Копирование 2.65 млн чисел туда и обратно
    заметно дешевле, чем держать в памяти вторую копию модели.
    """
    cur = {k: v.detach().clone() for k, v in lora_state_dict(model).items()}
    try:
        with torch.no_grad():
            sd = dict(model.state_dict())
            for k, v in snapshot.items():
                if k in sd:
                    sd[k].copy_(v)
        yield
    finally:
        with torch.no_grad():
            sd = dict(model.state_dict())
            for k, v in cur.items():
                sd[k].copy_(v)


def base_snapshot(model: nn.Module):
    """Снимок, при котором модель ведёт себя как исходная: все B обнулены."""
    out = {}
    for k, v in lora_state_dict(model).items():
        out[k] = torch.zeros_like(v) if "lora_B" in k else v.detach().clone()
    return out


# ====================================================================== модель

class Tmix(nn.Module):
    def __init__(self, args, layer_id):
        super().__init__()
        self.layer_id = layer_id
        self.head_size = args.head_size
        self.n_head = args.n_embd // args.head_size
        C = args.n_embd

        self.x_r = nn.Parameter(torch.empty(1, 1, C))
        self.x_w = nn.Parameter(torch.empty(1, 1, C))
        self.x_k = nn.Parameter(torch.empty(1, 1, C))
        self.x_v = nn.Parameter(torch.empty(1, 1, C))
        self.x_a = nn.Parameter(torch.empty(1, 1, C))
        self.x_g = nn.Parameter(torch.empty(1, 1, C))

        self.w0 = nn.Parameter(torch.empty(1, 1, C))
        self.w1 = nn.Parameter(torch.empty(C, args.d_decay))
        self.w2 = nn.Parameter(torch.empty(args.d_decay, C))

        self.a0 = nn.Parameter(torch.empty(1, 1, C))
        self.a1 = nn.Parameter(torch.empty(C, args.d_aaa))
        self.a2 = nn.Parameter(torch.empty(args.d_aaa, C))

        self.v0 = nn.Parameter(torch.empty(1, 1, C))
        self.v1 = nn.Parameter(torch.empty(C, args.d_mv))
        self.v2 = nn.Parameter(torch.empty(args.d_mv, C))

        self.g1 = nn.Parameter(torch.empty(C, args.d_gate))
        self.g2 = nn.Parameter(torch.empty(args.d_gate, C))

        self.k_k = nn.Parameter(torch.empty(1, 1, C))
        self.k_a = nn.Parameter(torch.empty(1, 1, C))
        self.r_k = nn.Parameter(torch.empty(self.n_head, self.head_size))

        self.time_shift = nn.ZeroPad2d((0, 0, 1, -1))
        self.receptance = nn.Linear(C, C, bias=False)
        self.key = nn.Linear(C, C, bias=False)
        self.value = nn.Linear(C, C, bias=False)
        self.output = nn.Linear(C, C, bias=False)
        self.ln_x = nn.GroupNorm(self.n_head, C, eps=64e-5)

    # ---- общая часть формул, одинаковая для обоих режимов
    def _pre(self, x, xx, v_first, B, T):
        C = x.shape[-1]
        H, N = self.n_head, self.head_size
        xr = x + xx * self.x_r
        xw = x + xx * self.x_w
        xk = x + xx * self.x_k
        xv = x + xx * self.x_v
        xa = x + xx * self.x_a
        xg = x + xx * self.x_g

        r = self.receptance(xr)
        w = -F.softplus(-(self.w0.float() + (torch.tanh(xw @ self.w1) @ self.w2).float())) - 0.5
        k = self.key(xk)
        v = self.value(xv)
        if self.layer_id == 0:
            v_first = v
        else:
            v = v + (v_first - v) * torch.sigmoid(self.v0 + (xv @ self.v1) @ self.v2)
        a = torch.sigmoid(self.a0 + (xa @ self.a1) @ self.a2)
        g = torch.sigmoid(xg @ self.g1) @ self.g2

        kk = k * self.k_k
        kk = F.normalize(kk.view(B, T, H, N), dim=-1, p=2.0).view(B, T, C)
        k = k * (1 + (a - 1) * self.k_a)
        return r, w, k, v, a, g, kk, v_first

    def forward(self, x, v_first, head_size, use_cuda):
        B, T, C = x.size()
        H, N = self.n_head, self.head_size
        xx = self.time_shift(x) - x
        r, w, k, v, a, g, kk, v_first = self._pre(x, xx, v_first, B, T)

        y = wkv7_op(r, w, k, v, -kk, kk * a, head_size, use_cuda).to(x.dtype)
        y = self.ln_x(y.view(B * T, C)).view(B, T, C)
        y = y + ((r.view(B, T, H, N) * k.view(B, T, H, N) * self.r_k)
                 .sum(dim=-1, keepdim=True) * v.view(B, T, H, N)).view(B, T, C)
        return self.output(y * g), v_first

    def step(self, x, v_first, shift, state):
        """x: [B, C]; shift: [B, C]; state: [B, H, N, N] float32."""
        B, C = x.shape
        H, N = self.n_head, self.head_size
        xx = (shift - x).unsqueeze(1)
        vf = v_first.unsqueeze(1)
        r, w, k, v, a, g, kk, vf = self._pre(x.unsqueeze(1), xx, vf, B, 1)
        r, w, k, v, a, g, kk = [t.squeeze(1) for t in (r, w, k, v, a, g, kk)]
        v_first = vf.squeeze(1)

        decay = torch.exp(-torch.exp(w.float())).view(B, H, 1, N)
        vk = v.float().view(B, H, N, 1) @ k.float().view(B, H, 1, N)
        ab = (-kk).float().view(B, H, N, 1) @ (kk * a).float().view(B, H, 1, N)
        state = state * decay + state @ ab + vk
        y = (state @ r.float().view(B, H, N, 1)).view(B, C).to(x.dtype)

        y = F.group_norm(y, num_groups=H, weight=self.ln_x.weight,
                         bias=self.ln_x.bias, eps=64e-5)
        y = y + ((r.view(B, H, N) * k.view(B, H, N) * self.r_k)
                 .sum(dim=-1, keepdim=True) * v.view(B, H, N)).view(B, C)
        return self.output(y * g), x, state, v_first


class Cmix(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.time_shift = nn.ZeroPad2d((0, 0, 1, -1))
        self.x_k = nn.Parameter(torch.empty(1, 1, args.n_embd))
        self.key = nn.Linear(args.n_embd, args.dim_ffn, bias=False)
        self.value = nn.Linear(args.dim_ffn, args.n_embd, bias=False)

    def forward(self, x):
        xx = self.time_shift(x) - x
        k = x + xx * self.x_k
        k = torch.relu(self.key(k)) ** 2
        return self.value(k)

    def step(self, x, shift):
        xx = shift - x
        k = x + xx * self.x_k.view(-1)
        k = torch.relu(self.key(k)) ** 2
        return self.value(k), x


class Block(nn.Module):
    def __init__(self, args, layer_id):
        super().__init__()
        self.layer_id = layer_id
        self.ln0 = nn.LayerNorm(args.n_embd) if layer_id == 0 else None
        self.ln1 = nn.LayerNorm(args.n_embd)
        self.ln2 = nn.LayerNorm(args.n_embd)
        self.att = Tmix(args, layer_id)
        self.ffn = Cmix(args)

    def forward(self, x, v_first, head_size, use_cuda):
        if self.ln0 is not None:
            x = self.ln0(x)
        xx, v_first = self.att(self.ln1(x), v_first, head_size, use_cuda)
        x = x + xx
        x = x + self.ffn(self.ln2(x))
        return x, v_first

    def step(self, x, v_first, s_att, s_wkv, s_ffn):
        if self.ln0 is not None:
            x = self.ln0(x)
        xx, s_att, s_wkv, v_first = self.att.step(self.ln1(x), v_first, s_att, s_wkv)
        x = x + xx
        xx, s_ffn = self.ffn.step(self.ln2(x), s_ffn)
        x = x + xx
        return x, v_first, s_att, s_wkv, s_ffn


class Args:
    pass


class RWKV7(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.head_size = args.head_size
        self.n_layer = args.n_layer
        self.n_embd = args.n_embd
        self.use_cuda_kernel = False
        self.grad_checkpoint = False
        self.emb = nn.Embedding(args.vocab_size, args.n_embd)
        self.blocks = nn.ModuleList([Block(args, i) for i in range(args.n_layer)])
        self.ln_out = nn.LayerNorm(args.n_embd)
        self.head = nn.Linear(args.n_embd, args.vocab_size, bias=False)

    # ---------------- обучение и замер: обычный проход по всей длине
    def forward(self, idx, return_hidden: bool = False):
        x = self.emb(idx)
        v_first = torch.empty_like(x)
        for block in self.blocks:
            if self.grad_checkpoint and self.training:
                x, v_first = torch.utils.checkpoint.checkpoint(
                    block, x, v_first, self.head_size, self.use_cuda_kernel,
                    use_reentrant=False)
            else:
                x, v_first = block(x, v_first, self.head_size, self.use_cuda_kernel)
        x = self.ln_out(x)
        if return_hidden:
            return x
        return self.head(x)

    # ---------------- порождение: пошагово, с резидентным состоянием
    def init_state(self, batch: int, device, dtype):
        N, H = self.head_size, self.n_embd // self.head_size
        s_att = torch.zeros(self.n_layer, batch, self.n_embd, device=device, dtype=dtype)
        s_wkv = torch.zeros(self.n_layer, batch, H, N, N, device=device, dtype=torch.float32)
        s_ffn = torch.zeros(self.n_layer, batch, self.n_embd, device=device, dtype=dtype)
        return [s_att, s_wkv, s_ffn]

    def step(self, tokens, state):
        """tokens: [B] int64. Возвращает logits [B, V] и обновлённое состояние."""
        x = self.emb(tokens)
        v_first = torch.empty_like(x)
        s_att, s_wkv, s_ffn = state
        for i, block in enumerate(self.blocks):
            x, v_first, a, w, f = block.step(x, v_first, s_att[i], s_wkv[i], s_ffn[i])
            s_att[i], s_wkv[i], s_ffn[i] = a, w, f
        x = self.ln_out(x)
        return self.head(x), [s_att, s_wkv, s_ffn]


# ====================================================================== загрузка

def args_from_state_dict(sd) -> Args:
    a = Args()
    a.vocab_size, a.n_embd = sd["emb.weight"].shape
    a.n_layer = 1 + max(int(k.split(".")[1]) for k in sd if k.startswith("blocks."))
    n_head, head_size = sd["blocks.0.att.r_k"].shape
    a.head_size = head_size
    a.d_decay = sd["blocks.0.att.w1"].shape[1]
    a.d_aaa = sd["blocks.0.att.a1"].shape[1]
    # у нулевого слоя v1/v2 не используются и в чекпойнте могут отсутствовать
    key = "blocks.1.att.v1" if "blocks.1.att.v1" in sd else "blocks.0.att.v1"
    a.d_mv = sd[key].shape[1]
    a.d_gate = sd["blocks.0.att.g1"].shape[1]
    a.dim_ffn = sd["blocks.0.ffn.key.weight"].shape[0]
    assert a.n_embd % head_size == 0
    return a


def build_model(path_or_none: Optional[str], cfg, verbose: bool = True) -> RWKV7:
    """Собирает модель. path_or_none=None => холостой режим (случайные веса)."""
    if path_or_none is None:
        a = Args()
        a.vocab_size = cfg.dry_vocab
        a.n_embd = cfg.dry_n_embd
        a.n_layer = cfg.dry_n_layer
        a.head_size = 32
        a.d_decay = a.d_aaa = 32
        a.d_mv = 16
        a.d_gate = 32
        a.dim_ffn = a.n_embd * 4
        model = RWKV7(a)
        for name, p in model.named_parameters():
            if p.dim() >= 2:
                fan_in = p.shape[-1] if "emb" not in name else p.shape[-1]
                nn.init.normal_(p, std=1.0 / math.sqrt(fan_in))
            else:
                nn.init.zeros_(p)
        with torch.no_grad():
            for mod in model.modules():
                if isinstance(mod, (nn.LayerNorm, nn.GroupNorm)):
                    mod.weight.fill_(1.0)
                    mod.bias.zero_()
            for b in model.blocks:
                b.att.k_k.fill_(0.5)
                b.att.k_a.fill_(0.5)
                b.att.w0.fill_(-1.0)
                b.att.a0.fill_(0.0)
                b.att.v0.fill_(0.0)
                b.att.r_k.normal_(std=0.02)
                for nm in ("x_r", "x_w", "x_k", "x_v", "x_a", "x_g"):
                    getattr(b.att, nm).fill_(0.5)
                b.ffn.x_k.fill_(0.5)
        if verbose:
            print(f"[model] холостой режим: {a.n_layer} слоёв, n_embd={a.n_embd}")
        return model

    sd = torch.load(path_or_none, map_location="cpu", weights_only=True)
    a = args_from_state_dict(sd)
    if verbose:
        print(f"[model] из чекпойнта: n_layer={a.n_layer} n_embd={a.n_embd} "
              f"head_size={a.head_size} vocab={a.vocab_size} dim_ffn={a.dim_ffn} "
              f"(d_decay={a.d_decay} d_aaa={a.d_aaa} d_mv={a.d_mv} d_gate={a.d_gate})")
    model = RWKV7(a)
    sd = {k: v.float() for k, v in sd.items()}
    # у нулевого слоя v0/v1/v2 в модели есть, а в чекпойнте нет: их значения не влияют
    if "blocks.0.att.v0" not in sd:
        sd["blocks.0.att.v0"] = sd["blocks.0.att.a0"].clone()
        sd["blocks.0.att.v1"] = torch.zeros_like(model.blocks[0].att.v1)
        sd["blocks.0.att.v2"] = torch.zeros_like(model.blocks[0].att.v2)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if verbose and (missing or unexpected):
        print(f"[model] missing={list(missing)[:6]} unexpected={list(unexpected)[:6]}")
    return model


def prepare(cfg, ckpt_path: Optional[str], verbose: bool = True):
    """Собирает модель, вставляет LoRA, выбирает ядро. Возвращает (model, info)."""
    device = cfg.device if (cfg.device != "cuda" or torch.cuda.is_available()) else "cpu"
    model = build_model(ckpt_path, cfg, verbose=verbose)
    for p in model.parameters():
        p.requires_grad_(False)
    n = inject_lora(model, cfg.lora_targets, cfg.lora_rank, cfg.lora_alpha)
    model = model.to(device=device, dtype=torch.float32)

    if cfg.kernel == "torch":
        use_cuda = False
    elif cfg.kernel == "cuda":
        use_cuda = try_load_cuda_kernel(model.head_size, verbose)
        if not use_cuda:
            raise RuntimeError("ядро CUDA затребовано явно, но не собралось")
    else:
        use_cuda = (device == "cuda") and try_load_cuda_kernel(model.head_size, verbose)
        if device == "cuda" and not use_cuda:
            raise RuntimeError(
                "на видеокарте ядро CUDA не поднялось, а запасная реализация на "
                "torch медленнее в разы: полный прогон на ней не влезет в сессию. "
                "Причина напечатана выше. Если вы сознательно хотите идти медленно, "
                "поставьте kernel=\"torch\" явно.")
    model.use_cuda_kernel = use_cuda

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    info = dict(device=device, lora_layers=n, trainable=trainable, total=total,
                kernel="cuda_fp32" if use_cuda else "torch")
    if verbose:
        print(f"[model] устройство={device} ядро={info['kernel']} "
              f"LoRA-слоёв={n} обучаемых параметров={trainable:,} из {total:,}")
    return model, info
