import torch
import torch.nn.functional as F
import h5py
import numpy as np

SBOX = torch.tensor(
    [
        0x63, 0x7C, 0x77, 0x7B, 0xF2, 0x6B, 0x6F, 0xC5, 0x30, 0x01, 0x67, 0x2B, 0xFE, 0xD7, 0xAB, 0x76,
        0xCA, 0x82, 0xC9, 0x7D, 0xFA, 0x59, 0x47, 0xF0, 0xAD, 0xD4, 0xA2, 0xAF, 0x9C, 0xA4, 0x72, 0xC0,
        0xB7, 0xFD, 0x93, 0x26, 0x36, 0x3F, 0xF7, 0xCC, 0x34, 0xA5, 0xE5, 0xF1, 0x71, 0xD8, 0x31, 0x15,
        0x04, 0xC7, 0x23, 0xC3, 0x18, 0x96, 0x05, 0x9A, 0x07, 0x12, 0x80, 0xE2, 0xEB, 0x27, 0xB2, 0x75,
        0x09, 0x83, 0x2C, 0x1A, 0x1B, 0x6E, 0x5A, 0xA0, 0x52, 0x3B, 0xD6, 0xB3, 0x29, 0xE3, 0x2F, 0x84,
        0x53, 0xD1, 0x00, 0xED, 0x20, 0xFC, 0xB1, 0x5B, 0x6A, 0xCB, 0xBE, 0x39, 0x4A, 0x4C, 0x58, 0xCF,
        0xD0, 0xEF, 0xAA, 0xFB, 0x43, 0x4D, 0x33, 0x85, 0x45, 0xF9, 0x02, 0x7F, 0x50, 0x3C, 0x9F, 0xA8,
        0x51, 0xA3, 0x40, 0x8F, 0x92, 0x9D, 0x38, 0xF5, 0xBC, 0xB6, 0xDA, 0x21, 0x10, 0xFF, 0xF3, 0xD2,
        0xCD, 0x0C, 0x13, 0xEC, 0x5F, 0x97, 0x44, 0x17, 0xC4, 0xA7, 0x7E, 0x3D, 0x64, 0x5D, 0x19, 0x73,
        0x60, 0x81, 0x4F, 0xDC, 0x22, 0x2A, 0x90, 0x88, 0x46, 0xEE, 0xB8, 0x14, 0xDE, 0x5E, 0x0B, 0xDB,
        0xE0, 0x32, 0x3A, 0x0A, 0x49, 0x06, 0x24, 0x5C, 0xc2, 0xD3, 0xAC, 0x62, 0x91, 0x95, 0xE4, 0x79,
        0xE7, 0xC8, 0x37, 0x6D, 0x8D, 0xD5, 0x4E, 0xA9, 0x6C, 0x56, 0xF4, 0xEA, 0x65, 0x7A, 0xAE, 0x08,
        0xBA, 0x78, 0x25, 0x2E, 0x1C, 0xA6, 0xB4, 0xC6, 0xE8, 0xDD, 0x74, 0x1F, 0x4B, 0xBD, 0x8B, 0x8A,
        0x70, 0x3E, 0xB5, 0x66, 0x48, 0x03, 0xF6, 0x0E, 0x61, 0x35, 0x57, 0xB9, 0x86, 0xC1, 0x1D, 0x9E,
        0xE1, 0xF8, 0x98, 0x11, 0x69, 0xD9, 0x8E, 0x94, 0x9B, 0x1E, 0x87, 0xE9, 0xCE, 0x55, 0x28, 0xDF,
        0x8C, 0xA1, 0x89, 0x0D, 0xBF, 0xE6, 0x42, 0x68, 0x41, 0x99, 0x2D, 0x0F, 0xB0, 0x54, 0xBB, 0x16,
    ],
    dtype=torch.long,
)

HW_TABLE = torch.tensor([bin(i).count("1") for i in range(256)], dtype=torch.float32)

def load_ascadv1(file_path='./ascad-variable.h5'):
    # Load ASCAD dataset
    with h5py.File(file_path, 'r') as f:
        train_X = torch.from_numpy(np.array(f['Profiling_traces/traces'])).float()
        train_y = torch.from_numpy(np.array(f['Profiling_traces/labels'])).long()
        test_X = torch.from_numpy(np.array(f["Attack_traces/traces"])).float()
        test_y = torch.from_numpy(np.array(f["Attack_traces/labels"])).long()

        train_X = (train_X - torch.mean(train_X)) / torch.std(train_X)
        test_X = (test_X - torch.mean(test_X)) / torch.std(test_X)
    return (train_X, train_y), (test_X, test_y)

def generate_sca_batch(
    batch_size: int = 64,
    trace_len: int = 512,
    noise_std: float = 1.5,
    leakage_scale: float = 1.0,
    leakage_idx: int | None = None,
    jitter: int = 0,
    fixed_key: int | None = None,
    seed: int | None = None,
    device: str | torch.device = "cpu",
):
    """
    以常態分布雜訊模擬側通道功耗 Trace。

    參數:
        fixed_key: 若指定 0..255 的整數，整批使用同一把金鑰；若為 None，每筆隨機抽樣 0..255。

    回傳:
        traces:    (batch_size, trace_len) float32 Tensor
        plaintext: (batch_size,) int64 Tensor
        key:       (batch_size,) int64 Tensor
        labels:    (batch_size,) int64 Tensor (SBOX[plaintext ^ key])
    """
    assert batch_size > 0, "batch_size 必須大於 0"
    assert trace_len > 0, "trace_len 必須大於 0"
    assert noise_std >= 0.0, "noise_std 不可為負數"
    assert jitter >= 0, "jitter 不可為負數"
    if fixed_key is not None:
        assert 0 <= fixed_key < 256, "fixed_key 必須介於 0..255"

    dev = torch.device(device)
    generator = None
    if seed is not None:
        generator = torch.Generator(device=dev)
        generator.manual_seed(seed)

    sbox = SBOX.to(dev)
    hw_table = HW_TABLE.to(dev)

    plaintext = torch.randint(0, 256, (batch_size,), generator=generator, device=dev, dtype=torch.long)
    if fixed_key is not None:
        key = torch.full((batch_size,), fill_value=int(fixed_key), device=dev, dtype=torch.long)
    else:
        key = torch.randint(0, 256, (batch_size,), generator=generator, device=dev, dtype=torch.long)

    labels = sbox[plaintext ^ key]

    # 基礎功耗洩漏：Hamming Weight 加上局部常態雜訊
    hw_leakage = hw_table[labels] * leakage_scale
    leakage_noise = torch.normal(
        mean=0.0,
        std=noise_std * 0.25,
        size=(batch_size,),
        generator=generator,
        device=dev,
    )
    total_leakage = hw_leakage + leakage_noise

    # 全域常態分布背景雜訊
    traces = torch.normal(
        mean=0.0,
        std=noise_std,
        size=(batch_size, trace_len),
        generator=generator,
        device=dev,
    )

    # 決定洩漏時間點與 jitter
    if leakage_idx is None:
        base_idx = int(torch.randint(0, trace_len, (1,), generator=generator, device=dev).item())
    else:
        assert 0 <= leakage_idx < trace_len, f"leakage_idx ({leakage_idx}) 超出 [0, {trace_len - 1}]"
        base_idx = int(leakage_idx)

    if jitter > 0:
        offsets = torch.randint(-jitter, jitter + 1, (batch_size,), generator=generator, device=dev)
        indices = torch.clamp(base_idx + offsets, 0, trace_len - 1)
    else:
        indices = torch.full((batch_size,), base_idx, device=dev, dtype=torch.long)

    row_indices = torch.arange(batch_size, device=dev)
    traces[row_indices, indices] += total_leakage

    return traces, plaintext, key, labels

def get_model_device(model: torch.nn.Module) -> torch.device:
    param = next(model.parameters(), None)
    if param is not None:
        return param.device
    buf = next(model.buffers(), None)
    if buf is not None:
        return buf.device
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_sbox_tensor(sbox, device: torch.device) -> torch.Tensor:
    sbox_t = torch.as_tensor(sbox, dtype=torch.long, device=device)
    assert sbox_t.ndim == 1 and sbox_t.numel() == 256, "SBOX 必須是一維且長度為 256"
    return sbox_t


@torch.no_grad()
def compute_key_log_scores(
    model: torch.nn.Module,
    traces,
    plaintexts,
    sbox,
    batch_size: int = 256,
    output_is_logits: bool = True,
    input_dtype: torch.dtype | None = torch.float32,
) -> torch.Tensor:
    model.eval()
    model_device = get_model_device(model)
    sbox_t = make_sbox_tensor(sbox, device=model_device)

    traces_tensor = torch.as_tensor(traces)
    pt_tensor = torch.as_tensor(plaintexts)

    n_traces = traces_tensor.shape[0]
    if pt_tensor.ndim > 1 and pt_tensor.shape[-1] == 1:
        pt_tensor = pt_tensor.squeeze(-1)
    assert pt_tensor.ndim == 1 and pt_tensor.shape[0] >= n_traces, (
        f"plaintexts 形狀需為 [N] 且長度 >= {n_traces}，目前為 {tuple(pt_tensor.shape)}"
    )

    all_log_v_probs = []
    out_device = model_device

    for start in range(0, n_traces, batch_size):
        end = min(start + batch_size, n_traces)
        x = traces_tensor[start:end].to(device=model_device)
        if input_dtype is not None:
            x = x.to(dtype=input_dtype)

        outputs = model(x)
        out_device = outputs.device
        if outputs.shape[-1] != 256:
            raise ValueError(
                f"模型輸出最後一維為 {outputs.shape[-1]}，但此函式假設 256 類（v = SBOX[pt ^ k]）。"
            )

        if output_is_logits:
            log_v_prob = F.log_softmax(outputs, dim=-1)
        else:
            probs = outputs.clamp_min(0.0)
            log_v_prob = torch.log(probs.clamp_min(1e-12))

        all_log_v_probs.append(log_v_prob)

    log_v_probs = torch.cat(all_log_v_probs, dim=0)  # [N, 256]
    sbox_aligned = sbox_t.to(device=out_device)
    pt = pt_tensor[:n_traces].to(device=out_device, dtype=torch.long)  # [N]

    keys = torch.arange(256, device=out_device).unsqueeze(0).expand(n_traces, 256)
    v_idx = sbox_aligned[pt.unsqueeze(1) ^ keys]  # [N, 256]

    key_log_scores = torch.gather(log_v_probs, dim=1, index=v_idx)  # [N, 256]
    assert torch.isfinite(key_log_scores).all(), (
        "key_log_scores 包含 NaN 或 Inf，請檢查模型輸出、輸入前處理或 output_is_logits 設定"
    )
    return key_log_scores


def rank_of_true_key(cumulative_scores: torch.Tensor, true_key: int) -> int:
    assert 0 <= true_key < 256, "true_key 必須介於 0..255"
    sorted_keys = torch.argsort(cumulative_scores, descending=True)
    rank = (sorted_keys == true_key).nonzero(as_tuple=True)[0][0].item()
    return int(rank)

@torch.no_grad()
def evaluate_ge_sr(
    model: torch.nn.Module,
    traces_test,
    plaintext_test,
    sbox,
    true_key: int,
    trace_n_list: list[int],
    num_mc: int = 1000,
    batch_size: int = 256,
    output_is_logits: bool = True,
    input_dtype: torch.dtype | None = torch.float32,
    seed: int | None = 42,
) -> dict[int, dict[str, float]]:
    assert 0 <= true_key < 256, "true_key 必須介於 0..255"
    traces_tensor = torch.as_tensor(traces_test)
    pt_tensor = torch.as_tensor(plaintext_test)
    if pt_tensor.ndim > 1 and pt_tensor.shape[-1] == 1:
        pt_tensor = pt_tensor.squeeze(-1)

    total_available = traces_tensor.shape[0]
    assert pt_tensor.ndim == 1 and pt_tensor.shape[0] >= total_available, "plaintext_test 長度不足"
    assert len(trace_n_list) > 0, "trace_n_list 不可為空"
    max_n = max(trace_n_list)
    assert total_available >= max_n, f"測試集數量 ({total_available}) 少於最大 trace_n ({max_n})"

    per_trace_scores = compute_key_log_scores(
        model=model,
        traces=traces_tensor,
        plaintexts=pt_tensor[:total_available],
        sbox=sbox,
        batch_size=batch_size,
        output_is_logits=output_is_logits,
        input_dtype=input_dtype,
    )

    score_device = per_trace_scores.device
    generator = None
    if seed is not None:
        generator = torch.Generator(device=score_device)
        generator.manual_seed(seed)

    results: dict[int, dict[str, float]] = {}

    for n in trace_n_list:
        ranks = torch.zeros(num_mc, dtype=torch.float32, device=score_device)
        successes = torch.zeros(num_mc, dtype=torch.float32, device=score_device)

        for mc in range(num_mc):
            idx = torch.randperm(total_available, generator=generator, device=score_device)[:n]
            cum_score = per_trace_scores[idx].sum(dim=0)

            r = rank_of_true_key(cum_score, true_key)
            ranks[mc] = float(r)
            successes[mc] = 1.0 if r == 0 else 0.0

        ge = ranks.mean().item()
        sr = successes.mean().item()

        results[n] = {
            "GE": ge,
            "SR": sr,
        }

    return results