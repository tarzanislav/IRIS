using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;

namespace Iris.Numerics;

/// <summary>
/// Which vector instructions the numerics use on this processor in this build: a native file knows only the
/// instructions it was compiled for, so the same processor can show AVX2 + FMA with one file and SSE with another.
/// </summary>
public static class VectorPath
{
    /// <summary>"AVX2 + FMA", "AVX", "SSE (128-bit)", "NEON (128-bit)" or "none".</summary>
    public static string Name =>
        Avx2.IsSupported && Fma.IsSupported ? "AVX2 + FMA"
        : Avx.IsSupported ? "AVX"
        : AdvSimd.IsSupported ? "NEON (128-bit)"
        : Vector128.IsHardwareAccelerated ? "SSE (128-bit)"
        : "none";
}
