# Reverse Diffusion Simulation

While the inspiration for writing this came from the reverse
diffusion process that is used in text-image and text-video
generation, where the scoring function in reverse time is an
SDE. This code simulates how we can potentially get very close
scoring results by solving the SDE with Kahan summation via
the Euler-Maruyama method.
