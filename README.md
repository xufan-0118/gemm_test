# cuBLAS GemmBatched Test

一个用于测试和验证 NVIDIA cuBLAS 库中 `cublasGemmBatchedEx` 函数的示例程序。

## 项目简介

本项目实现了批量矩阵乘法 (Batch Matrix Multiplication) 的测试程序，使用 cuBLAS 库进行 GPU 加速计算，并与 CPU 实现进行结果对比验证。

### 主要特性

- ✅ 使用 `cublasGemmBatchedEx` API 进行批量矩阵乘法
- ✅ 支持列主序 (Column-Major) 存储格式
- ✅ CPU 参考实现用于结果验证
- ✅ 完整的错误检查机制 (CUDA 和 cuBLAS)
- ✅ 清晰的代码结构和注释

## 文件结构

```
test_blas/
├── README.md                      # 项目文档
├── cublas_gemm_batched_test.cu   # 主测试程序
├── Makefile                       # 编译配置 (可选)
└── build/                         # 编译输出目录 (自动生成)
```

## 系统要求

### 必需环境

- NVIDIA GPU (支持 CUDA)
- CUDA Toolkit (推荐 11.0 或更高版本)
- C++ 编译器 (支持 C++11 或更高)
- NVIDIA cuBLAS 库 (通常随 CUDA Toolkit 一起安装)

### 验证环境

检查 CUDA 是否正确安装:

```bash
nvcc --version
```

检查 GPU 设备:

```bash
nvidia-smi
```

## 编译与运行

### 快速开始

**编译程序:**

```bash
nvcc -o cublas_gemm_batched_test cublas_gemm_batched_test.cu -lcublas
```

**运行测试:**

```bash
./cublas_gemm_batched_test
```

### 编译选项

**优化版本 (推荐用于性能测试):**

```bash
nvcc -O3 -o cublas_gemm_batched_test cublas_gemm_batched_test.cu -lcublas
```

**调试版本:**

```bash
nvcc -g -G -o cublas_gemm_batched_test cublas_gemm_batched_test.cu -lcublas
```

**指定 GPU 架构 (根据你的 GPU 调整):**

```bash
# 对于 RTX 30 系列 (Ampere)
nvcc -arch=sm_86 -o cublas_gemm_batched_test cublas_gemm_batched_test.cu -lcublas

# 对于 RTX 40 系列 (Ada Lovelace)
nvcc -arch=sm_89 -o cublas_gemm_batched_test cublas_gemm_batched_test.cu -lcublas

# 对于 V100 (Volta)
nvcc -arch=sm_70 -o cublas_gemm_batched_test cublas_gemm_batched_test.cu -lcublas
```

### 使用 Makefile (可选)

你可以创建一个 `Makefile` 来简化编译流程。

## 程序说明

### 测试配置

当前默认配置:

```cpp
const int batchCount = 2;  // 批次数量
const int m = 16;          // 矩阵 A 和 C 的行数
const int n = 16;          // 矩阵 B 和 C 的列数
const int k = 16;          // 矩阵 A 的列数和矩阵 B 的行数
```

### 矩阵操作

程序执行以下矩阵乘法操作 (列主序):

```
C[i] = A[i] × B[i]
```

其中 `i ∈ [0, batchCount-1]`

- **A**: `m × k` 矩阵
- **B**: `k × n` 矩阵
- **C**: `m × n` 矩阵 (结果)

### 输出示例

成功运行后，程序会输出:

```
Batch 0 CPU reference (column-major layout displayed as rows):
[矩阵数据...]

Batch 0 cuBLAS result:
[矩阵数据...]

Batch 1 CPU reference (column-major layout displayed as rows):
[矩阵数据...]

Batch 1 cuBLAS result:
[矩阵数据...]

PASS: results match
```

## 代码结构

### 主要函数

1. **`initializeMatrix_colmajor`**
   - 使用确定性值初始化列主序矩阵
   - 便于调试和结果验证

2. **`cpu_gemm_colmajor`**
   - CPU 实现的矩阵乘法
   - 作为 GPU 计算的参考标准

3. **`printMatrix_colmajor`**
   - 以行主序格式打印列主序矩阵
   - 方便人类阅读

4. **`main`**
   - 分配主机和设备内存
   - 执行 CPU 和 GPU 计算
   - 验证结果并报告

### 错误处理

程序使用宏进行完整的错误检查:

- `CHECK_CUDA`: 检查 CUDA API 调用
- `CHECK_CUBLAS`: 检查 cuBLAS API 调用

## 性能优化建议

1. **调整矩阵大小**: 增加 `m`, `n`, `k` 以测试更大的矩阵
2. **增加批次数**: 增加 `batchCount` 以充分利用 GPU 并行能力
3. **使用流 (Streams)**: 对于大规模批处理，考虑使用 CUDA Streams
4. **性能分析**: 使用 `nvprof` 或 `nsight` 进行性能分析

## 常见问题

### 编译错误

**问题**: `fatal error: cublas_v2.h: No such file or directory`

**解决方案**: 确保 CUDA 已正确安装，或显式指定头文件路径:

```bash
nvcc -I/usr/local/cuda/include -o cublas_gemm_batched_test cublas_gemm_batched_test.cu -L/usr/local/cuda/lib64 -lcublas
```

### 运行时错误

**问题**: `CUDA error: out of memory`

**解决方案**: 减小矩阵大小或批次数

**问题**: `CUBLAS error: [错误码]`

**解决方案**: 检查:
- GPU 驱动版本是否匹配 CUDA 版本
- 矩阵维度是否正确设置
- 设备指针是否正确初始化

## 扩展方向

- [ ] 添加不同数据类型支持 (FP16, FP64, INT8)
- [ ] 实现性能基准测试
- [ ] 支持非批量连续存储的矩阵
- [ ] 添加 `cublasGemmStridedBatchedEx` 对比测试
- [ ] 实现自定义 CUDA kernel 对比
- [ ] 添加命令行参数支持

## 参考资源

- [NVIDIA cuBLAS Documentation](https://docs.nvidia.com/cuda/cublas/)
- [CUDA C Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)
- [cuBLAS API Reference](https://docs.nvidia.com/cuda/cublas/index.html#cublas-GemmBatchedEx)

## 许可证

本项目仅用于学习和测试目的。

## 作者

如有问题或建议，欢迎提出 Issue 或 Pull Request。

---

**最后更新**: 2026-01-12
