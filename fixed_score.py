"""计算定点分数块，验证在线 Softmax 的单行状态。直接运行本文件即可自检。"""

from math import exp, fsum, isclose
from random import Random


HEAD_DIM = 16
TILE_SIZE = 4
INPUT_FRACTION_BITS = 12
INPUT_SCALE = 1 << INPUT_FRACTION_BITS
INPUT_MIN = -(1 << 15)
INPUT_MAX = (1 << 15) - 1

# 两个有 12 位小数的整数相乘后，乘积有 24 位小数。
SCORE_FRACTION_BITS = 2 * INPUT_FRACTION_BITS


def quantize_input(value):
    """把浮点数编码为有 12 位小数的 16 位有符号整数。"""
    # 输入超过表示范围时，取最近的端点。例如 8.0 会编码成 32767。
    clipped = min(max(value, INPUT_MIN / INPUT_SCALE), INPUT_MAX / INPUT_SCALE)
    # round 取最近的整数。刚好在两个整数中间时，取偶数。
    return round(clipped * INPUT_SCALE)


def fixed_score(query, key):
    """返回一个整数分数，除以 2**24 后得到它代表的数值。"""
    if len(query) != HEAD_DIM or len(key) != HEAD_DIM:
        raise ValueError("query 和 key 都必须恰好有 16 个元素")

    accumulator = 0
    for query_value, key_value in zip(query, key):
        query_raw = quantize_input(query_value)
        key_raw = quantize_input(key_value)
        accumulator += query_raw * key_raw

    # D=16 时，注意力的缩放系数 1/sqrt(D) 等于 1/4。
    # 算术右移两位相当于除以 4 并向下取整，分数仍然保留 24 位小数。
    # Python 的整数会自动扩展，RTL 的有符号点积累加器需要至少 36 位。
    return accumulator >> 2


def score_tile(q, k, q_start, k_start, causal):
    """返回一个 4×4 整数分数块及对应的布尔有效标志。"""
    if not 0 <= q_start <= len(q) - TILE_SIZE:
        raise ValueError("q_start 必须指向一个完整的 Q 块")
    if not 0 <= k_start <= len(k) - TILE_SIZE:
        raise ValueError("k_start 必须指向一个完整的 K 块")

    scores = []
    valid = []
    for row in range(TILE_SIZE):
        query_idx = q_start + row
        score_row = []
        valid_row = []
        for col in range(TILE_SIZE):
            key_idx = k_start + col
            score_row.append(fixed_score(q[query_idx], k[key_idx]))
            # 用矩阵中的全局下标判断因果掩码，避免把每个块都当成对角块。
            valid_row.append(not causal or key_idx <= query_idx)
        scores.append(score_row)
        valid.append(valid_row)

    return scores, valid


def update_row_state(scores, valid, state):
    """将一行分数合入在线 Softmax 状态 (m, l)，初始状态是 (None, 0.0)。"""
    old_max, old_sum = state
    visible_scores = []
    for score, is_valid in zip(scores, valid, strict=True):
        if is_valid:
            visible_scores.append(score / (1 << SCORE_FRACTION_BITS))

    if not visible_scores:
        return state

    tile_max = max(visible_scores)
    if old_max is None:
        new_max = tile_max
        previous_sum = 0.0
    else:
        new_max = max(old_max, tile_max)
        # 旧权重以 old_max 为基准，先换成 new_max 再和这一块相加。
        previous_sum = old_sum * exp(old_max - new_max)

    tile_sum = fsum(exp(score - new_max) for score in visible_scores)
    return new_max, previous_sum + tile_sum


def verify_row_state():
    """验证首块、跨块重缩放、掩码以及最大值保持不变。"""
    score_scale = 1 << SCORE_FRACTION_BITS
    empty = (None, 0.0)
    state = update_row_state([0, 0, 9 * score_scale, 0], [True, True, False, False], empty)
    assert state == (0.0, 2.0)

    state = update_row_state([2 * score_scale] * TILE_SIZE, [True, True, False, False], state)
    assert state[0] == 2.0
    assert isclose(state[1], 2 + 2 * exp(-2), rel_tol=1e-15)

    masked_scores = [9 * score_scale] * TILE_SIZE
    masked_flags = [False] * TILE_SIZE
    assert update_row_state(masked_scores, masked_flags, state) == state
    assert update_row_state(masked_scores, masked_flags, empty) == empty

    state = update_row_state([score_scale] * TILE_SIZE, [True, False, False, False], state)
    assert state[0] == 2.0
    assert isclose(state[1], 2 + 2 * exp(-2) + exp(-1), rel_tol=1e-15)

    print("PASS: 在线 Softmax 单行首次更新、重缩放、全屏蔽与最大值不变")


def report_score_accuracy():
    """对比 320 个定点和浮点分数，误差范围只包含缩放后的 QK 打分。"""
    rng = Random(2026)
    errors = []
    for _ in range(20):
        q = [[rng.uniform(-2, 2) for _ in range(HEAD_DIM)] for _ in range(TILE_SIZE)]
        k = [[rng.uniform(-2, 2) for _ in range(HEAD_DIM)] for _ in range(TILE_SIZE)]
        scores, _ = score_tile(q, k, 0, 0, causal=False)
        for row, query in enumerate(q):
            for col, key in enumerate(k):
                expected = fsum(a * b for a, b in zip(query, key, strict=True)) / 4
                actual = scores[row][col] / (1 << SCORE_FRACTION_BITS)
                errors.append(actual - expected)

    max_error = max(abs(error) for error in errors)
    mse = fsum(error * error for error in errors) / len(errors)
    # 输入在 [-2, 2] 内，不会饱和。每个输入的舍入误差不超过半个量化步长。
    rounding_error = 0.5 / INPUT_SCALE
    score_bound = (HEAD_DIM / 4) * (4 * rounding_error + rounding_error**2)
    # 缩放右移的向下取整最多再引入不到一个分数最低位的误差。
    assert max_error <= score_bound + 1 / (1 << SCORE_FRACTION_BITS)
    print(f"定点 QK 对照: {len(errors)} 个分数, max_abs_error={max_error:.6e}, MSE={mse:.6e}")



def verify_score_tile():
    """覆盖对角块、对角线两侧的块，以及关闭因果掩码的情况。"""
    # 每一行的第一个元素都不同，便于发现取错 Q 或 K 行的问题。
    q = []
    k = []
    for index in range(32):
        q.append([(index + 1) / 16] + [0.0] * (HEAD_DIM - 1))
        k.append([-(index + 1) / 16] + [0.0] * (HEAD_DIM - 1))

    all_valid = [[True] * TILE_SIZE for _ in range(TILE_SIZE)]
    all_masked = [[False] * TILE_SIZE for _ in range(TILE_SIZE)]
    lower_triangle = [
        [True, False, False, False],
        [True, True, False, False],
        [True, True, True, False],
        [True, True, True, True],
    ]
    cases = [
        (4, 0, True, all_valid),
        (4, 4, True, lower_triangle),
        (0, 4, True, all_masked),
        (0, 4, False, all_valid),
    ]
    for q_start, k_start, causal, expected_valid in cases:
        scores, valid = score_tile(q, k, q_start, k_start, causal)
        assert valid == expected_valid, (q_start, k_start, causal)
        assert len(scores) == TILE_SIZE
        for row in range(TILE_SIZE):
            assert len(scores[row]) == TILE_SIZE
            for col in range(TILE_SIZE):
                expected_score = fixed_score(q[q_start + row], k[k_start + col])
                assert scores[row][col] == expected_score, (q_start, k_start, row, col)

    print(f"PASS: {len(cases)} 组 4×4 分数块与掩码")



def verify():
    # 16 个 1.0 与 16 个 -0.5 的点积为 -8.0，缩放后为 -2.0。
    score = fixed_score([1.0] * HEAD_DIM, [-0.5] * HEAD_DIM)
    assert score == -33_554_432
    assert score / (1 << SCORE_FRACTION_BITS) == -2.0

    # 检查正负饱和、量化到一半时取偶数，以及负数右移的方向。
    assert quantize_input(8.0) == 32_767
    assert quantize_input(-9.0) == -32_768
    assert quantize_input(0.5 / INPUT_SCALE) == 0
    assert quantize_input(1.5 / INPUT_SCALE) == 2
    one_lsb = 1 / INPUT_SCALE
    zeros = [0.0] * (HEAD_DIM - 1)
    assert fixed_score([one_lsb] + zeros, [-one_lsb] + zeros) == -1

    # 最大正点积出现在所有输入都是最小负数时。
    # 这组输入的未缩放累加结果为 2**34，可用于检查未来 RTL 是否溢出。
    assert fixed_score([-8.0] * HEAD_DIM, [-8.0] * HEAD_DIM) == 1 << 32

    print(f"PASS: 定点分数 raw={score}，解码后={score / (1 << SCORE_FRACTION_BITS)}")


if __name__ == "__main__":
    verify()
    verify_score_tile()
    verify_row_state()
    report_score_accuracy()
