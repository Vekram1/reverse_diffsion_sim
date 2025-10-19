import argparse
import math
import numpy as np
import torch


def set_seed(seed: int):
    torch.manual_seed(seed) # inititalize torch RNG globally
    np.random.seed(seed)    # initialize numpy RNG globally


def drift_fn(x, t):
    """
    Toy 'drift' used in reverse diffusion step.
    Make it mildly nonlinear so we get varied magnitudes.
    """
    # scale ~ O(1), depends on time to emulate schedule
    a = 0.2 + 0.8 * (t)  # grows slightly as t decreases
    return -a * torch.tanh(x)


def sigma_fn(t):
    """
    Toy noise schedule: decreases over time (reverse direction).
    """
    return 0.5 * (t + 0.1)  # strictly positive


@torch.no_grad()
def simulate_path_naive(x0, N, dt, device, dtype, generator=None):
    """
    Naive integrator: x <- x + inc
    """
    print("Simulating naive path...")
    x = x0.clone().to(device=device, dtype=dtype)
    sqrt_dt = math.sqrt(dt)
    for k in range(N):
        # time goes from 1 -> eps in N steps; represent as fraction
        t = 1.0 - (k / N)
        t_tensor = torch.full((x.shape[0],), t, device=device, dtype=dtype)

        drift = drift_fn(x, t_tensor)
        sig = sigma_fn(t_tensor)
        z = torch.randn(x.shape, device=x.device, dtype=dtype, generator=generator)
        inc = drift * dt + sig[:, None] * sqrt_dt * z
        x = x + inc
    return x


@torch.no_grad()
def simulate_path_kahan_mixed(x0, N, dt, device, low_dtype=torch.float16, generator=None):
    # Keep accumulator in float32
    print("Simulating Kahan path...")
    x = x0.to(device=device, dtype=torch.float32)
    c = torch.zeros_like(x, dtype=torch.float32)
    sqrt_dt = math.sqrt(dt)

    for k in range(N):
        t = 1.0 - (k / N)
        t_vec32 = torch.full(
            (x.shape[0],), t, device=device, dtype=torch.float32)

        drift32 = drift_fn(x, t_vec32)
        sigma32 = sigma_fn(t_vec32)
        z16 = torch.randn(x.shape, device=x.device, dtype=low_dtype, generator=generator)  # low-precision noise
        inc32 = drift32 * dt + sigma32[:, None] * sqrt_dt * z16.to(torch.float32)

        # Kahan in FP32
        y = inc32 - c
        t_ = x + y
        c = (t_ - x) - y
        x = t_

    return x



@torch.no_grad()
def simulate_path_reference(x0, N, dt, device, generator=None):
    """
    High-precision (float64) naive integrator as a reference.
    """
    print("Simulating reference path in float64...")
    x = x0.clone().to(device=device, dtype=torch.float64)
    sqrt_dt = math.sqrt(dt)
    for k in range(N):
        # print(k)
        t = 1.0 - (k / N)
        t_tensor = torch.full(
            (x.shape[0],), t, device=device, dtype=torch.float64)

        drift = drift_fn(x, t_tensor)
        sig = sigma_fn(t_tensor)
        z = torch.randn(x.shape, device=x.device, dtype=torch.float64, generator=generator)
        inc = drift * dt + sig[:, None] * sqrt_dt * z
        x = x + inc
    return x # final state in float64 (matrches x0 dtype)
 

def main():
    parser = argparse.ArgumentParser(
        description="Kahan-compensated reverse-diffusion toy demo")
    parser.add_argument("--batch", type=int, default=8192,
                        help="number of 1D latents")
    parser.add_argument("--steps", type=int, default=1000,
                        help="number of reverse steps (N)")
    parser.add_argument("--dtype", type=str, default="float16", choices=["float16", "float32"],
                        help="low-precision dtype to stress rounding")
    parser.add_argument("--seed", type=int, default=123, help="random seed")
    parser.add_argument("--cpu", action="store_true", help="force CPU")
    args = parser.parse_args()

    set_seed(args.seed) 

    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    low_dtype = {"float16": torch.float16, "float32": torch.float32}[args.dtype]

    B = args.batch
    N = args.steps
    T = 1.0
    eps = 1e-3
    dt = (T - eps) / N  # positive; we conceptually integrate from T -> eps

    # Initialize 'noisy' terminal state like x_T ~ N(0, I)
    # Shape: (B, D). We'll do D=1 to keep things simple/fast but vectorized.

    # this is a vector of initial points in float64 for reference simulation
    # it represents x_T ~ N(0, I) , fully diffused
    D = 1
    xT64 = torch.randn(B, D, dtype=torch.float64, device=device)

    if device.type == "cuda":
        noise_gen = torch.Generator(device=device)
    else:
        noise_gen = torch.Generator()
    noise_gen.manual_seed(args.seed) 
    base_noise_state = noise_gen.get_state()

    def reset_noise():
        noise_gen.set_state(base_noise_state.clone())

    # x_ref is also in float64. It is a vector of shape (B, D) and represents x_0 
    reset_noise()
    x_ref = simulate_path_reference(xT64, N, dt, device=device, generator=noise_gen)

    # x_naive is also in low precision. It is a vector of shape (B, D) and represents x_0
    reset_noise()
    x_naive = simulate_path_naive(xT64.to(low_dtype), N, dt, device=device, dtype=low_dtype, generator=noise_gen)

    # x_kahan is also in low precision. It is a vector of shape (B, D) and represents x_0
    # the only difference vs x_naive is the Kahan summation in the integrator
    # we simulate in mixed precision: accumulator in float32, increments in low_dtype
    # and use kahan summation to reduce error
    reset_noise()
    x_kahan = simulate_path_kahan_mixed(
        xT64.to(low_dtype), N, dt, device=device, low_dtype=low_dtype, generator=noise_gen)

    # Compare against reference
    def l2(a, b):
        return torch.linalg.norm((a - b).to(torch.float64)).item()

    err_naive = l2(x_naive, x_ref)
    err_kahan = l2(x_kahan, x_ref)

    # Also report mean absolute error for intuition
    mae_naive = torch.mean(
        torch.abs((x_naive - x_ref).to(torch.float64))).item()
    mae_kahan = torch.mean(
        torch.abs((x_kahan - x_ref).to(torch.float64))).item()

    print(
        f"Device: {device.type} | Low dtype: {args.dtype} | B={B} | N={N} | dt≈{dt:.3e}")
    print(f"L2 error vs ref (fp32 normal v. fp64 normal)            : {err_naive:.6e}")
    print(f"L2 error vs ref (fp32 kahan v. fp64 normal)             : {err_kahan:.6e}")
    print(f"Mean Absolute error vs ref (fp32 normal v. fp64 normal) : {mae_naive:.6e}")
    print(f"Mean absolute error vs ref (fp32 kahan v. fp64 normal)  : {mae_kahan:.6e}")

    # Quick sanity: show a few sample components
    with np.printoptions(precision=6, suppress=True):
        print("\nSample rows [fp64 normal | fp32 normal | fp32 kahan]:")
        sample_rows = min(3, x_ref.shape[0])
        for i in range(sample_rows):
            r = x_ref[i, 0].item()
            n = x_naive[i, 0].item()
            k = x_kahan[i, 0].item()
            print(f"{r:+.6f}  |  {n:+.6f}  |  {k:+.6f}")


if __name__ == "__main__":
    main()
