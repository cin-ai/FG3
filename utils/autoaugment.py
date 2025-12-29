"""
Copy from https://github.com/DeepVoltaire/AutoAugment/blob/master/autoaugment.py
"""

from PIL import Image, ImageEnhance, ImageOps
import numpy as np
import random

__all__ = ['AutoAugImageNetPolicy', 'AutoAugCIFAR10Policy', 'AutoAugSVHNPolicy']


class AutoAugImageNetPolicy(object):
    def __init__(self, fillcolor=(128, 128, 128), mask_fillcoloe=0):
        self.policies = [
            SubPolicy(0.4, "posterize", 8, 0.6, "rotate", 9, fillcolor),
            SubPolicy(0.6, "solarize", 5, 0.6, "autocontrast", 5, fillcolor),
            SubPolicy(0.8, "equalize", 8, 0.6, "equalize", 3, fillcolor),
            SubPolicy(0.6, "posterize", 7, 0.6, "posterize", 6, fillcolor),
            SubPolicy(0.4, "equalize", 7, 0.2, "solarize", 4, fillcolor),

            SubPolicy(0.4, "equalize", 4, 0.8, "rotate", 8, fillcolor),
            SubPolicy(0.6, "solarize", 3, 0.6, "equalize", 7, fillcolor),
            SubPolicy(0.8, "posterize", 5, 1.0, "equalize", 2, fillcolor),
            SubPolicy(0.2, "rotate", 3, 0.6, "solarize", 8, fillcolor),
            SubPolicy(0.6, "equalize", 8, 0.4, "posterize", 6, fillcolor),

            SubPolicy(0.8, "rotate", 8, 0.4, "color", 0, fillcolor),
            SubPolicy(0.4, "rotate", 9, 0.6, "equalize", 2, fillcolor),
            SubPolicy(0.0, "equalize", 7, 0.8, "equalize", 8, fillcolor),
            SubPolicy(0.6, "invert", 4, 1.0, "equalize", 8, fillcolor),
            SubPolicy(0.6, "color", 4, 1.0, "contrast", 8, fillcolor),

            SubPolicy(0.8, "rotate", 8, 1.0, "color", 2, fillcolor),
            SubPolicy(0.8, "color", 8, 0.8, "solarize", 7, fillcolor),
            SubPolicy(0.4, "sharpness", 7, 0.6, "invert", 8, fillcolor),
            SubPolicy(0.6, "shearX", 5, 1.0, "equalize", 9, fillcolor),
            SubPolicy(0.4, "color", 0, 0.6, "equalize", 3, fillcolor),

            SubPolicy(0.4, "equalize", 7, 0.2, "solarize", 4, fillcolor),
            SubPolicy(0.6, "solarize", 5, 0.6, "autocontrast", 5, fillcolor),
            SubPolicy(0.6, "invert", 4, 1.0, "equalize", 8, fillcolor),
            SubPolicy(0.6, "color", 4, 1.0, "contrast", 8, fillcolor)
        ]

        self.policies_mask = [
            SubPolicy_mask(0.4, "posterize", 8, 0.6, "rotate", 9, mask_fillcoloe),
            SubPolicy_mask(0.6, "solarize", 5, 0.6, "autocontrast", 5, mask_fillcoloe),
            SubPolicy_mask(0.8, "equalize", 8, 0.6, "equalize", 3, mask_fillcoloe),
            SubPolicy_mask(0.6, "posterize", 7, 0.6, "posterize", 6, mask_fillcoloe),
            SubPolicy_mask(0.4, "equalize", 7, 0.2, "solarize", 4, mask_fillcoloe),

            SubPolicy_mask(0.4, "equalize", 4, 0.8, "rotate", 8, mask_fillcoloe),
            SubPolicy_mask(0.6, "solarize", 3, 0.6, "equalize", 7, mask_fillcoloe),
            SubPolicy_mask(0.8, "posterize", 5, 1.0, "equalize", 2, mask_fillcoloe),
            SubPolicy_mask(0.2, "rotate", 3, 0.6, "solarize", 8, mask_fillcoloe),
            SubPolicy_mask(0.6, "equalize", 8, 0.4, "posterize", 6, mask_fillcoloe),

            SubPolicy_mask(0.8, "rotate", 8, 0.4, "color", 0, mask_fillcoloe),
            SubPolicy_mask(0.4, "rotate", 9, 0.6, "equalize", 2, mask_fillcoloe),
            SubPolicy_mask(0.0, "equalize", 7, 0.8, "equalize", 8, mask_fillcoloe),
            SubPolicy_mask(0.6, "invert", 4, 1.0, "equalize", 8, mask_fillcoloe),
            SubPolicy_mask(0.6, "color", 4, 1.0, "contrast", 8, mask_fillcoloe),

            SubPolicy_mask(0.8, "rotate", 8, 1.0, "color", 2, mask_fillcoloe),
            SubPolicy_mask(0.8, "color", 8, 0.8, "solarize", 7, mask_fillcoloe),
            SubPolicy_mask(0.4, "sharpness", 7, 0.6, "invert", 8, mask_fillcoloe),
            SubPolicy_mask(0.6, "shearX", 5, 1.0, "equalize", 9, mask_fillcoloe),
            SubPolicy_mask(0.4, "color", 0, 0.6, "equalize", 3, mask_fillcoloe),

            SubPolicy_mask(0.4, "equalize", 7, 0.2, "solarize", 4, mask_fillcoloe),
            SubPolicy_mask(0.6, "solarize", 5, 0.6, "autocontrast", 5, mask_fillcoloe),
            SubPolicy_mask(0.6, "invert", 4, 1.0, "equalize", 8, mask_fillcoloe),
            SubPolicy_mask(0.6, "color", 4, 1.0, "contrast", 8, mask_fillcoloe)
        ]

    def __call__(self, img, is_mask):
        policy_idx = random.randint(0, len(self.policies) - 1)
        if is_mask:
            return self.policies_mask[policy_idx](img, self.policies[policy_idx])
        else:
            return self.policies[policy_idx](img)

    def __repr__(self):
        return "AutoAugment ImageNet Policy"


class AutoAugCIFAR10Policy(object):
    def __init__(self, fillcolor=(128, 128, 128)):
        self.policies = [
            SubPolicy(0.1, "invert", 7, 0.2, "contrast", 6, fillcolor),
            SubPolicy(0.7, "rotate", 2, 0.3, "translateX", 9, fillcolor),
            SubPolicy(0.8, "sharpness", 1, 0.9, "sharpness", 3, fillcolor),
            SubPolicy(0.5, "shearY", 8, 0.7, "translateY", 9, fillcolor),
            SubPolicy(0.5, "autocontrast", 8, 0.9, "equalize", 2, fillcolor),

            SubPolicy(0.2, "shearY", 7, 0.3, "posterize", 7, fillcolor),
            SubPolicy(0.4, "color", 3, 0.6, "brightness", 7, fillcolor),
            SubPolicy(0.3, "sharpness", 9, 0.7, "brightness", 9, fillcolor),
            SubPolicy(0.6, "equalize", 5, 0.5, "equalize", 1, fillcolor),
            SubPolicy(0.6, "contrast", 7, 0.6, "sharpness", 5, fillcolor),

            SubPolicy(0.7, "color", 7, 0.5, "translateX", 8, fillcolor),
            SubPolicy(0.3, "equalize", 7, 0.4, "autocontrast", 8, fillcolor),
            SubPolicy(0.4, "translateY", 3, 0.2, "sharpness", 6, fillcolor),
            SubPolicy(0.9, "brightness", 6, 0.2, "color", 8, fillcolor),
            SubPolicy(0.5, "solarize", 2, 0.0, "invert", 3, fillcolor),

            SubPolicy(0.2, "equalize", 0, 0.6, "autocontrast", 0, fillcolor),
            SubPolicy(0.2, "equalize", 8, 0.8, "equalize", 4, fillcolor),
            SubPolicy(0.9, "color", 9, 0.6, "equalize", 6, fillcolor),
            SubPolicy(0.8, "autocontrast", 4, 0.2, "solarize", 8, fillcolor),
            SubPolicy(0.1, "brightness", 3, 0.7, "color", 0, fillcolor),

            SubPolicy(0.4, "solarize", 5, 0.9, "autocontrast", 3, fillcolor),
            SubPolicy(0.9, "translateY", 9, 0.7, "translateY", 9, fillcolor),
            SubPolicy(0.9, "autocontrast", 2, 0.8, "solarize", 3, fillcolor),
            SubPolicy(0.8, "equalize", 8, 0.1, "invert", 3, fillcolor),
            SubPolicy(0.7, "translateY", 9, 0.9, "autocontrast", 1, fillcolor)
        ]

    def __call__(self, img):
        policy_idx = random.randint(0, len(self.policies) - 1)
        return self.policies[policy_idx](img)

    def __repr__(self):
        return "AutoAugment CIFAR10 Policy"


class AutoAugSVHNPolicy(object):
    def __init__(self, fillcolor=(128, 128, 128)):
        self.policies = [
            SubPolicy(0.9, "shearX", 4, 0.2, "invert", 3, fillcolor),
            SubPolicy(0.9, "shearY", 8, 0.7, "invert", 5, fillcolor),
            SubPolicy(0.6, "equalize", 5, 0.6, "solarize", 6, fillcolor),
            SubPolicy(0.9, "invert", 3, 0.6, "equalize", 3, fillcolor),
            SubPolicy(0.6, "equalize", 1, 0.9, "rotate", 3, fillcolor),

            SubPolicy(0.9, "shearX", 4, 0.8, "autocontrast", 3, fillcolor),
            SubPolicy(0.9, "shearY", 8, 0.4, "invert", 5, fillcolor),
            SubPolicy(0.9, "shearY", 5, 0.2, "solarize", 6, fillcolor),
            SubPolicy(0.9, "invert", 6, 0.8, "autocontrast", 1, fillcolor),
            SubPolicy(0.6, "equalize", 3, 0.9, "rotate", 3, fillcolor),

            SubPolicy(0.9, "shearX", 4, 0.3, "solarize", 3, fillcolor),
            SubPolicy(0.8, "shearY", 8, 0.7, "invert", 4, fillcolor),
            SubPolicy(0.9, "equalize", 5, 0.6, "translateY", 6, fillcolor),
            SubPolicy(0.9, "invert", 4, 0.6, "equalize", 7, fillcolor),
            SubPolicy(0.3, "contrast", 3, 0.8, "rotate", 4, fillcolor),

            SubPolicy(0.8, "invert", 5, 0.0, "translateY", 2, fillcolor),
            SubPolicy(0.7, "shearY", 6, 0.4, "solarize", 8, fillcolor),
            SubPolicy(0.6, "invert", 4, 0.8, "rotate", 4, fillcolor),
            SubPolicy(0.3, "shearY", 7, 0.9, "translateX", 3, fillcolor),
            SubPolicy(0.1, "shearX", 6, 0.6, "invert", 5, fillcolor),

            SubPolicy(0.7, "solarize", 2, 0.6, "translateY", 7, fillcolor),
            SubPolicy(0.8, "shearY", 4, 0.8, "invert", 8, fillcolor),
            SubPolicy(0.7, "shearX", 9, 0.8, "translateY", 3, fillcolor),
            SubPolicy(0.8, "shearY", 5, 0.7, "autocontrast", 3, fillcolor),
            SubPolicy(0.7, "shearX", 2, 0.1, "invert", 5, fillcolor)
        ]

    def __call__(self, img):
        policy_idx = random.randint(0, len(self.policies) - 1)
        return self.policies[policy_idx](img)

    def __repr__(self):
        return "AutoAugment SVHN Policy"


class SubPolicy(object):
    def __init__(self, p1, operation1, magnitude_idx1, p2, operation2, magnitude_idx2, fillcolor=(128, 128, 128)):
        ranges = {
            "shearX": np.linspace(0, 0.3, 10),
            "shearY": np.linspace(0, 0.3, 10),
            "translateX": np.linspace(0, 150 / 331, 10),
            "translateY": np.linspace(0, 150 / 331, 10),
            "rotate": np.linspace(0, 30, 10),
            "color": np.linspace(0.0, 0.9, 10),
            "posterize": np.round(np.linspace(8, 4, 10), 0).astype(int),
            "solarize": np.linspace(256, 0, 10),
            "contrast": np.linspace(0.0, 0.9, 10),
            "sharpness": np.linspace(0.0, 0.9, 10),
            "brightness": np.linspace(0.0, 0.9, 10),
            "autocontrast": [0] * 10,
            "equalize": [0] * 10,
            "invert": [0] * 10
        }

        def rotate_with_fill(img, magnitude):
            rot = img.convert("RGBA").rotate(magnitude)
            return Image.composite(rot, Image.new("RGBA", rot.size, (128,) * 4), rot).convert(img.mode)

        func = {
            "shearX": lambda img, magnitude: img.transform(
                img.size, Image.AFFINE, (1, magnitude * random.choice([-1, 1]), 0, 0, 1, 0),
                Image.BICUBIC, fillcolor=fillcolor),
            "shearY": lambda img, magnitude: img.transform(
                img.size, Image.AFFINE, (1, 0, 0, magnitude * random.choice([-1, 1]), 1, 0),
                Image.BICUBIC, fillcolor=fillcolor),
            "translateX": lambda img, magnitude: img.transform(
                img.size, Image.AFFINE, (1, 0, magnitude * img.size[0] * random.choice([-1, 1]), 0, 1, 0),
                fillcolor=fillcolor),
            "translateY": lambda img, magnitude: img.transform(
                img.size, Image.AFFINE, (1, 0, 0, 0, 1, magnitude * img.size[1] * random.choice([-1, 1])),
                fillcolor=fillcolor),
            "rotate": lambda img, magnitude: rotate_with_fill(img, magnitude),
            # "rotate": lambda img, magnitude: img.rotate(magnitude * random.choice([-1, 1])),
            "color": lambda img, magnitude: ImageEnhance.Color(img).enhance(1 + magnitude * random.choice([-1, 1])),
            "posterize": lambda img, magnitude: ImageOps.posterize(img, magnitude),
            "solarize": lambda img, magnitude: ImageOps.solarize(img, magnitude),
            "contrast": lambda img, magnitude: ImageEnhance.Contrast(img).enhance(
                1 + magnitude * random.choice([-1, 1])),
            "sharpness": lambda img, magnitude: ImageEnhance.Sharpness(img).enhance(
                1 + magnitude * random.choice([-1, 1])),
            "brightness": lambda img, magnitude: ImageEnhance.Brightness(img).enhance(
                1 + magnitude * random.choice([-1, 1])),
            "autocontrast": lambda img, magnitude: ImageOps.autocontrast(img),
            "equalize": lambda img, magnitude: ImageOps.equalize(img),
            "invert": lambda img, magnitude: ImageOps.invert(img)
        }

        # self.name = "{}_{:.2f}_and_{}_{:.2f}".format(
        #     operation1, ranges[operation1][magnitude_idx1],
        #     operation2, ranges[operation2][magnitude_idx2])
        self.p1 = p1
        self.operation1 = func[operation1]
        self.magnitude1 = ranges[operation1][magnitude_idx1]
        self.p2 = p2
        self.operation2 = func[operation2]
        self.magnitude2 = ranges[operation2][magnitude_idx2]

    def __call__(self, img):
        if random.random() < self.p1:
            img = self.operation1(img, self.magnitude1)
        if random.random() < self.p2:
            img = self.operation2(img, self.magnitude2)
        return img

# class SubPolicy_mask(object):
#     def __init__(self, p1, operation1, magnitude_idx1, p2, operation2, magnitude_idx2, fillcolor=0):
#         ranges = {
#             "shearX": np.linspace(0, 0.3, 10),
#             "shearY": np.linspace(0, 0.3, 10),
#             "translateX": np.linspace(0, 150 / 331, 10),
#             "translateY": np.linspace(0, 150 / 331, 10),
#             "rotate": np.linspace(0, 30, 10),
#             "color": np.linspace(0.0, 0.9, 10),
#             "posterize": np.round(np.linspace(8, 4, 10), 0).astype(int),
#             "solarize": np.linspace(256, 0, 10),
#             "contrast": np.linspace(0.0, 0.9, 10),
#             "sharpness": np.linspace(0.0, 0.9, 10),
#             "brightness": np.linspace(0.0, 0.9, 10),
#             "autocontrast": [0] * 10,
#             "equalize": [0] * 10,
#             "invert": [0] * 10
#         }

#         self.allowed_ops = {
#             "shearX", "shearY", "translateX", "translateY", "rotate"
#         }

        
#         # def rotate_with_fill(img, magnitude):
            
#             # # 确保旋转角度与原始图像一致
#             # magnitude = self.magnitude1 if operation1 == "rotate" else self.magnitude2
#             # if img.mode != '1':
#             #     img = img.convert('1')
#             # rotated_img = img.rotate(magnitude, fillcolor=0, resample=Image.NEAREST)
#             # return rotated_img

#         def rotate_with_fill(img, magnitude):
#             rotated = img.rotate(magnitude, expand=True, fillcolor=0)
#             return rotated


#         func = {
#             "shearX": lambda img, magnitude: img.transform(
#                 img.size, Image.AFFINE, (1, magnitude * random.choice([-1, 1]), 0, 0, 1, 0),
#                 Image.NEAREST, fillcolor=0),  # 使用NEAREST插值
#             "shearY": lambda img, magnitude: img.transform(
#                 img.size, Image.AFFINE, (1, 0, 0, magnitude * random.choice([-1, 1]), 1, 0),
#                 Image.NEAREST, fillcolor=0),
#             "translateX": lambda img, magnitude: img.transform(
#                 img.size, Image.AFFINE, (1, 0, magnitude * img.size[0] * random.choice([-1, 1]), 0, 1, 0),
#                 fillcolor=0),
#             "translateY": lambda img, magnitude: img.transform(
#                 img.size, Image.AFFINE, (1, 0, 0, 0, 1, magnitude * img.size[1] * random.choice([-1, 1])),
#                 fillcolor=0),
#             "rotate": lambda img, magnitude: rotate_with_fill(img, magnitude),
#             # "shearX": lambda img, magnitude: img.transform(
#             #     img.size, Image.AFFINE, (1, magnitude * random.choice([-1, 1]), 0, 0, 1, 0),
#             #     Image.BICUBIC, fillcolor=0),
#             # "shearY": lambda img, magnitude: img.transform(
#             #     img.size, Image.AFFINE, (1, 0, 0, magnitude * random.choice([-1, 1]), 1, 0),
#             #     Image.BICUBIC, fillcolor=0),
#             # "translateX": lambda img, magnitude: img.transform(
#             #     img.size, Image.AFFINE, (1, 0, magnitude * img.size[0] * random.choice([-1, 1]), 0, 1, 0),
#             #     fillcolor=0),
#             # "translateY": lambda img, magnitude: img.transform(
#             #     img.size, Image.AFFINE, (1, 0, 0, 0, 1, magnitude * img.size[1] * random.choice([-1, 1])),
#             #     fillcolor=0),
#             # "rotate": lambda img, magnitude: rotate_with_fill(img, magnitude),
#             # "rotate": lambda img, magnitude: img.rotate(magnitude * random.choice([-1, 1])),
#             "color": lambda img, magnitude: ImageEnhance.Color(img).enhance(1 + magnitude * random.choice([-1, 1])),
#             "posterize": lambda img, magnitude: ImageOps.posterize(img, magnitude),
#             "solarize": lambda img, magnitude: ImageOps.solarize(img, magnitude),
#             "contrast": lambda img, magnitude: ImageEnhance.Contrast(img).enhance(
#                 1 + magnitude * random.choice([-1, 1])),
#             "sharpness": lambda img, magnitude: ImageEnhance.Sharpness(img).enhance(
#                 1 + magnitude * random.choice([-1, 1])),
#             "brightness": lambda img, magnitude: ImageEnhance.Brightness(img).enhance(
#                 1 + magnitude * random.choice([-1, 1])),
#             "autocontrast": lambda img, magnitude: ImageOps.autocontrast(img),
#             "equalize": lambda img, magnitude: ImageOps.equalize(img),
#             "invert": lambda img, magnitude: ImageOps.invert(img)
#         }

#         # self.name = "{}_{:.2f}_and_{}_{:.2f}".format(
#         #     operation1, ranges[operation1][magnitude_idx1],
#         #     operation2, ranges[operation2][magnitude_idx2])
#         self.p1 = p1
#         self.operation1 = func[operation1]
#         self.magnitude1 = ranges[operation1][magnitude_idx1]
#         self.p2 = p2
#         self.operation2 = func[operation2]
#         self.magnitude2 = ranges[operation2][magnitude_idx2]
        
    
#     def __call__(self, img, original_policy=None):
        
#         if img.mode != '1':
#             img = img.convert('1')
            
#         if random.random() < self.p1 and self.operation1 in self.allowed_ops:
#             # 如果提供了原始策略，使用原始策略的参数
#             if original_policy and hasattr(original_policy, 'magnitude1'):
#                 magnitude = original_policy.magnitude1
#             else:
#                 magnitude = self.magnitude1
                
#             img = self.operation1(img, magnitude)
#             img = img.point(lambda x: 255 if x > 127 else 0).convert('1')
        
#         if random.random() < self.p2 and self.operation2 in self.allowed_ops:
#             # 如果提供了原始策略，使用原始策略的参数
#             if original_policy and hasattr(original_policy, 'magnitude2'):
#                 magnitude = original_policy.magnitude2
#             else:
#                 magnitude = self.magnitude2
                
#             img = self.operation2(img, magnitude)
#             img = img.point(lambda x: 255 if x > 127 else 0).convert('1')
            
#         return img


    # def __call__(self, img):
    #     if random.random() < self.p1:
    #         img = self.operation1(img, self.magnitude1)
    #     if random.random() < self.p2:
    #         img = self.operation2(img, self.magnitude2)
    #     return img


import random
import numpy as np
from PIL import Image, ImageEnhance, ImageOps

class SubPolicy_mask(object):
    def __init__(self, p1, operation1, magnitude_idx1, p2, operation2, magnitude_idx2, fillcolor=0):
        ranges = {
            "shearX": np.linspace(0, 0.3, 10),
            "shearY": np.linspace(0, 0.3, 10),
            "translateX": np.linspace(0, 150 / 331, 10),
            "translateY": np.linspace(0, 150 / 331, 10),
            "rotate": np.linspace(0, 30, 10),
            "color": np.linspace(0.0, 0.9, 10),
            "posterize": np.round(np.linspace(8, 4, 10), 0).astype(int),
            "solarize": np.linspace(256, 0, 10),
            "contrast": np.linspace(0.0, 0.9, 10),
            "sharpness": np.linspace(0.0, 0.9, 10),
            "brightness": np.linspace(0.0, 0.9, 10),
            "autocontrast": [0] * 10,
            "equalize": [0] * 10,
            "invert": [0] * 10
        }

        self.allowed_ops = {"shearX", "shearY", "translateX", "translateY", "rotate"}

        # 定义旋转函数：保持大小不变 + 黑色填充
        def rotate_with_fill(img, magnitude):
            w, h = img.size
            # 先旋转（expand=True 会扩展画布）
            rotated = img.rotate(magnitude, expand=True, fillcolor=fillcolor)
            # 中心裁剪回原图大小
            left = (rotated.width - w) // 2
            top = (rotated.height - h) // 2
            right = left + w
            bottom = top + h
            cropped = rotated.crop((left, top, right, bottom))
            # print(f"Rotate called with angle={magnitude}")  # debug 输出
            return cropped

        func = {
            "shearX": lambda img, magnitude: img.transform(
                img.size, Image.AFFINE, (1, magnitude * random.choice([-1, 1]), 0, 0, 1, 0),
                Image.NEAREST, fillcolor=fillcolor),
            "shearY": lambda img, magnitude: img.transform(
                img.size, Image.AFFINE, (1, 0, 0, magnitude * random.choice([-1, 1]), 1, 0),
                Image.NEAREST, fillcolor=fillcolor),
            "translateX": lambda img, magnitude: img.transform(
                img.size, Image.AFFINE, (1, 0, magnitude * img.size[0] * random.choice([-1, 1]), 0, 1, 0),
                fillcolor=fillcolor),
            "translateY": lambda img, magnitude: img.transform(
                img.size, Image.AFFINE, (1, 0, 0, 0, 1, magnitude * img.size[1] * random.choice([-1, 1])),
                fillcolor=fillcolor),
            "rotate": lambda img, magnitude: rotate_with_fill(img, magnitude),
            "color": lambda img, magnitude: ImageEnhance.Color(img).enhance(1 + magnitude * random.choice([-1, 1])),
            "posterize": lambda img, magnitude: ImageOps.posterize(img, magnitude),
            "solarize": lambda img, magnitude: ImageOps.solarize(img, magnitude),
            "contrast": lambda img, magnitude: ImageEnhance.Contrast(img).enhance(1 + magnitude * random.choice([-1, 1])),
            "sharpness": lambda img, magnitude: ImageEnhance.Sharpness(img).enhance(1 + magnitude * random.choice([-1, 1])),
            "brightness": lambda img, magnitude: ImageEnhance.Brightness(img).enhance(1 + magnitude * random.choice([-1, 1])),
            "autocontrast": lambda img, magnitude: ImageOps.autocontrast(img),
            "equalize": lambda img, magnitude: ImageOps.equalize(img),
            "invert": lambda img, magnitude: ImageOps.invert(img)
        }

        # 保存操作名和函数
        self.p1 = p1
        self.op_name1 = operation1
        self.operation1 = func[operation1]
        self.magnitude1 = ranges[operation1][magnitude_idx1]

        self.p2 = p2
        self.op_name2 = operation2
        self.operation2 = func[operation2]
        self.magnitude2 = ranges[operation2][magnitude_idx2]

    def __call__(self, img, original_policy=None):
        if img.mode != '1':
            img = img.convert('1')

        if random.random() < self.p1 and self.op_name1 in self.allowed_ops:
            magnitude = original_policy.magnitude1 if (original_policy and hasattr(original_policy, 'magnitude1')) else self.magnitude1
            img = self.operation1(img, magnitude)
            img = img.point(lambda x: 255 if x > 127 else 0).convert('1')

        if random.random() < self.p2 and self.op_name2 in self.allowed_ops:
            magnitude = original_policy.magnitude2 if (original_policy and hasattr(original_policy, 'magnitude2')) else self.magnitude2
            img = self.operation2(img, magnitude)
            img = img.point(lambda x: 255 if x > 127 else 0).convert('1')

        return img

