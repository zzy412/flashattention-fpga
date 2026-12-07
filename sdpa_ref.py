"""单头自注意力的 FP64 参考模型，直接运行本文件即可自检。

Q、K、V 各有 S 行，每行对应一个 token。Q 和 K 每行有 D 个数，
V 每行有多少个数，输出就有多少列。列表下标从 0 开始。
需要 Python 3.10 或更新版本，只使用标准库。
"""

from math import exp, fsum, sqrt
from random import Random


def dot(a, b):
    """对应元素相乘，再把乘积加起来。"""
    products = []
    # strict=True 要求两个向量等长。fsum 用于提高浮点求和的精度。
    for a_value, b_value in zip(a, b, strict=True):
        products.append(a_value * b_value)
    return fsum(products)


def dense_sdpa(q, k, v, causal):
    """一次算完一行的可见分数，作为分块版本的对照。"""
    head_dim = len(q[0])
    scale = 1 / sqrt(head_dim)
    output = []

    for query_index, query in enumerate(q):
        # 因果模式下，第 i 行只能看到第 0 到第 i 个 key。
        # Python 切片不包含右端点，因此这里要加 1。
        end = len(k)
        if causal:
            end = query_index + 1

        scores = []
        for key in k[:end]:
            scores.append(dot(query, key) * scale)

        # 先减去本行最大分数，使指数函数的输入不大于 0。
        maximum = max(scores)
        weights = []
        for score in scores:
            weights.append(exp(score - maximum))

        denominator = fsum(weights)
        probabilities = []
        for weight in weights:
            probabilities.append(weight / denominator)

        # zip(*v[:end]) 把 V 的可见行按列取出，每列单独做一次加权求和。
        output_row = []
        for value_column in zip(*v[:end]):
            output_row.append(dot(probabilities, value_column))
        output.append(output_row)

    return output


def tiled_sdpa(q, k, v, causal, query_tile, key_tile):
    """分批读取 K/V，用在线 Softmax 合并各批的结果。"""
    scale = 1 / sqrt(len(q[0]))
    value_dim = len(v[0])
    output = []

    for q_start in range(0, len(q), query_tile):
        queries = q[q_start:q_start + query_tile]

        # 当前 Q 块内的每一行都维护三份状态。
        # maxima 保存历史最大分数。None 表示还未处理任何可见 key。
        # denominators 保存指数权重之和，也就是 Softmax 的分母。
        # accumulators 保存指数权重乘 V 的累加结果，也就是输出分子。
        maxima = [None] * len(queries)
        denominators = [0.0] * len(queries)
        accumulators = []
        for _ in queries:
            accumulators.append([0.0] * value_dim)

        for k_start in range(0, len(k), key_tile):
            # min 让最后一个不足 key_tile 行的块也能参与计算。
            k_end = min(k_start + key_tile, len(k))
            for row, query in enumerate(queries):
                query_index = q_start + row
                end = k_end
                if causal:
                    end = min(k_end, query_index + 1)
                if end <= k_start:
                    # 对当前查询而言，整个 KV 块都被屏蔽，行状态保持原样。
                    continue

                scores = []
                for key in k[k_start:end]:
                    scores.append(dot(query, key) * scale)

                old_max = maxima[row]
                tile_max = max(scores)
                if old_max is None:
                    new_max = tile_max
                    rescale = 0.0
                else:
                    new_max = max(old_max, tile_max)
                    # 旧分母和旧分子都基于 old_max。
                    # 乘 exp(old_max - new_max) 后，两者就能和新块相加。
                    rescale = exp(old_max - new_max)

                weights = []
                for score in scores:
                    weights.append(exp(score - new_max))

                partial = []
                for value_column in zip(*v[k_start:end]):
                    partial.append(dot(weights, value_column))

                maxima[row] = new_max
                denominators[row] = rescale * denominators[row] + fsum(weights)

                updated_accumulator = []
                for old_value, new_value in zip(accumulators[row], partial, strict=True):
                    updated_accumulator.append(rescale * old_value + new_value)
                accumulators[row] = updated_accumulator

        # 当前 Q 块遍历完所有 KV 块后，再用最终分母归一化每一行。
        for accumulator, denominator in zip(accumulators, denominators, strict=True):
            output_row = []
            for value in accumulator:
                output_row.append(value / denominator)
            output.append(output_row)

    return output


def check(q, k, v, causal, query_tile, key_tile):
    """逐元素对比两种实现，返回该组输入的最大绝对误差。"""
    expected = dense_sdpa(q, k, v, causal)
    actual = tiled_sdpa(q, k, v, causal, query_tile, key_tile)

    differences = []
    for actual_row, expected_row in zip(actual, expected, strict=True):
        for actual_value, expected_value in zip(actual_row, expected_row, strict=True):
            differences.append(abs(actual_value - expected_value))
    error = max(differences)

    # 因果模式下，第一个查询只能看到 V 的第一行。
    first_causal_row_wrong = causal and actual[0] != v[0]
    if error > 1e-12 or first_causal_row_wrong:
        raise AssertionError(f"{len(q)=}, {causal=}, {error=}")
    return error


def verify():
    """用固定种子生成可复现的输入，并检查块边界和重缩放。"""
    rng = Random(2026)
    errors = []
    # 每项依次给出序列长度、头维度、Q 块大小和 KV 块大小。
    # 第二组配置刻意留出不完整的尾块。
    shapes = [(32, 16, 4, 4), (7, 4, 3, 2)]
    for sequence, dim, query_tile, key_tile in shapes:
        for _ in range(20):
            matrices = []
            for _ in range(3):
                matrix = []
                for _ in range(sequence):
                    row = []
                    for _ in range(dim):
                        row.append(rng.uniform(-2, 2))
                    matrix.append(row)
                matrices.append(matrix)
            q, k, v = matrices

            for causal in (False, True):
                errors.append(check(q, k, v, causal, query_tile, key_tile))

    # 第二个 KV 块的分数更高，能检查旧分子和旧分母是否正确重缩放。
    q = [[1.0]] * 4
    k = [[0.0], [0.0], [10.0], [10.0]]
    v = [[1.0], [1.0], [-1.0], [-1.0]]
    for causal in (False, True):
        errors.append(check(q, k, v, causal, 2, 2))

    print(f"PASS: {len(errors)} FP64 comparisons, max absolute error = {max(errors):.6e}")


if __name__ == "__main__":
    verify()
