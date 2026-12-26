import numpy as np

coeffs = np.loadtxt("coeffs.txt")

with open("fir_coeffs.h", "w") as file:

    file.write("#ifndef FIR_COEFFS_H\n")
    file.write("#define FIR_COEFFS_H\n\n")

    file.write(
        f"static const float COEFFS[{len(coeffs)}] = {{\n"
    )

    for i, coefficient in enumerate(coeffs):

        comma = "," if i < len(coeffs) - 1 else ""

        file.write(
            f"    {coefficient:.12f}f{comma}\n"
        )

    file.write("};\n\n")
    file.write("#endif\n")

print("C++ coefficient header generated.")