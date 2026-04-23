#!/usr/bin/env python3

import torch

def quantize_4bit(tensor):
    """
    Simule une quantification 4-bit pour un tenseur PyTorch.
    Ceci est une implémentation simplifiée à des fins de démonstration.
    """
    # Trouver les valeurs min et max pour la normalisation
    min_val = tensor.min()
    max_val = tensor.max()

    # Calculer l'échelle et le zéro-point pour la quantification affine
    # Nous utilisons 16 niveaux (2^4) pour la quantification 4-bit
    num_levels = 16
    scale = (max_val - min_val) / (num_levels - 1)
    zero_point = -min_val / scale

    # Quantifier le tenseur
    quantized_tensor = torch.round(tensor / scale + zero_point)
    
    # Clamper les valeurs pour s'assurer qu'elles sont dans la plage 4-bit [0, 15]
    quantized_tensor = torch.clamp(quantized_tensor, 0, num_levels - 1)

    # Convertir en entier (représentation 4-bit)
    quantized_tensor = quantized_tensor.to(torch.uint8)

    return quantized_tensor, scale, zero_point

def dequantize_4bit(quantized_tensor, scale, zero_point):
    """
    Déquantifie un tenseur 4-bit.
    """
    dequantized_tensor = (quantized_tensor.float() - zero_point) * scale
    return dequantized_tensor

if __name__ == "__main__":
    # Exemple de tenseur de poids d'un modèle (float32)
    original_weights = torch.randn(2, 4) * 10.0
    print("Poids originaux (float32):\n", original_weights)

    # Quantification 4-bit
    quantized_weights, scale, zero_point = quantize_4bit(original_weights)
    print("\nTenseur quantifié (4-bit, représenté en uint8):\n", quantized_weights)
    print(f"Échelle: {scale:.4f}, Zéro-point: {zero_point:.4f}")

    # Déquantification
    dequantized_weights = dequantize_4bit(quantized_weights, scale, zero_point)
    print("\nPoids déquantifiés (float32):\n", dequantized_weights)

    # Calcul de l'erreur de quantification (MSE)
    mse = torch.mean((original_weights - dequantized_weights)**2)
    print(f"\nErreur quadratique moyenne (MSE) après quantification/déquantification: {mse:.4f}")

    print("\nCe script démontre le concept de quantification 4-bit. Pour une implémentation réelle dans PyTorch, des bibliothèques comme `torch.quantization` ou des solutions tierces sont utilisées.")
