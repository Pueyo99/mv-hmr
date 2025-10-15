import torch


class PastelColors:
    COLORS = [
        (255, 179, 186),  # Light Pink
        (135, 206, 235),  # Sky Blue
        (189, 252, 201),  # Mint Green
        (255, 255, 224),  # Light Yellow
        (186, 85, 211),  # Medium Orchid
        (255, 228, 196),  # Bisque
        (144, 238, 144),  # Light Green
        (255, 160, 122),  # Light Salmon
        (238, 130, 238),  # Violet
        (32, 178, 170),  # Light Sea Green
        (205, 92, 92),  # Indian Red
        (173, 216, 230),  # Light Blue
        (255, 218, 185),  # Peach Puff
        (72, 209, 204),  # Medium Turquoise
        (221, 160, 221),  # Plum
        (255, 250, 205),  # Lemon Chiffon
        (106, 90, 205),  # Slate Blue
        (175, 238, 238),  # Pale Turquoise
        (255, 105, 180),  # Hot Pink
        (123, 104, 238),  # Medium Slate Blue
        (255, 239, 213),  # Papaya Whip
        (255, 192, 203),  # Pink
        (255, 255, 240),  # Ivory
        (186, 85, 211),  # Medium Orchid
        (255, 228, 181),  # Moccasin
        (100, 149, 237),  # Cornflower Blue
        (240, 255, 240),  # Honeydew
        (224, 255, 255),  # Light Cyan
        (160, 32, 240),  # Purple
        (152, 251, 152),  # Pale Green
        (173, 216, 230),  # Light Blue
        (147, 112, 219),  # Medium Slate Blue
    ]

    @staticmethod
    def as_tensor():
        """Convert the color list to a PyTorch tensor."""
        return torch.tensor(PastelColors.COLORS, dtype=torch.float32) / 255.0
