# Deployment

This folder contains the files used to prepare the trained student model for the Renesas RA6M3 microcontroller.

| File | Purpose |
| --- | --- |
| [deployment_model/tiny_student_beta0p25_seed45.pt](deployment_model/tiny_student_beta0p25_seed45.pt) | Copy of the chosen PyTorch student checkpoint; the standalone exporters use it by default. |
| [ra6m3/export_model_weights.py](ra6m3/export_model_weights.py) | Exports the model weights and biases as FP32 C arrays. |
| [ra6m3/export_test_vectors.py](ra6m3/export_test_vectors.py) | Exports preprocessed Oxford inputs and their expected PyTorch predictions. |
| [ra6m3/tiny_student_inference.c](ra6m3/tiny_student_inference.c) | Implements the student model's target-domain prediction in C. |
| [ra6m3/tiny_student_inference.h](ra6m3/tiny_student_inference.h) | Declares the prediction function, which accepts 51 preprocessed features and returns SOH as a fraction. |
| [ra6m3/generated/model_weights.h](ra6m3/generated/model_weights.h) | Generated weights and dimensions used by the C implementation. |
| [ra6m3/generated/test_vectors.h](ra6m3/generated/test_vectors.h) | Generated inputs and expected outputs for checking microcontroller predictions against PyTorch. |

The `__init__.py` files support Python package imports.

Generate both headers from the chosen student in `runs/`, from the project root:

```bash
python scripts/reproduce_main.py --export
```

Alternatively, use the standalone exporters with the copied deployment checkpoint:

```bash
python deployment/ra6m3/export_model_weights.py
python deployment/ra6m3/export_test_vectors.py
```

Copy these four files into the appropriate source folder of the microcontroller project in **Renesas e² studio**:

- `ra6m3/tiny_student_inference.c`
- `ra6m3/tiny_student_inference.h`
- `ra6m3/generated/model_weights.h`
- `ra6m3/generated/test_vectors.h`
