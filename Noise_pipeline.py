"""
noise_pipeline.py

Combine parsing utilities and a configurable Noiser that randomly applies one of the
specified noise layers. You can import the functions or run as a CLI.

Example (programmatic):

    from noise_pipeline import apply_noise
    out = apply_noise(encoded_and_cover, device="cuda", noise_specs=[
        "Jpeg(50)", "Jpeg(60)", "Jpeg(70)", "Jpeg(80)", "Jpeg(90)",
        "sp(0.1)", "Gaussian_noise(0.0,0.15)", "dropout(0.5,0.5)",
        "cropout((0.7,0.7),(0.7,0.7))", "gaussian(5,1.5)"
    ], add_identity=False)

Example (CLI, mirrors your provided args):

    python noise_pipeline.py --noise \
        "Jpeg(50)" "Jpeg(60)" "Jpeg(70)" "Jpeg(80)" "Jpeg(90)" \
        "sp(0.1)" "Gaussian_noise(0.0,0.15)" "Gaussian_noise(0.0,0.15)" \
        "dropout(0.5,0.5)" "cropout((0.7,0.7),(0.7,0.7))" "gaussian(5,1.5)"

Notes:
- Use '+' to compose noises that should be applied sequentially as a single option,
  e.g., "Jpeg(70)+gaussian(5,1.2)".
- The parser accepts both `identity` and `identity()`.
"""
from __future__ import annotations

import argparse
import re
import random
from typing import List, Tuple, Union

import torch
import torch.nn as nn
from Noise_module import *



# -----------------------------
# Parsing helpers
# -----------------------------
Pair = Tuple[Tuple[float, float], Tuple[float, float]]

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def _parse_pair(match_groups: Tuple[str, str]) -> Pair:
    heights = match_groups[0].split(",")
    hmin = float(heights[0])
    hmax = float(heights[1])
    widths = match_groups[1].split(",")
    wmin = float(widths[0])
    wmax = float(widths[1])
    return (hmin, hmax), (wmin, wmax)


class Identity(nn.Module):
    """A no-op layer that returns the input unchanged."""

    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x



def parse_cropout(cropout_command: str) -> Cropout:
    matches = re.match(r"cropout\(\((\d+\.*\d*,\d+\.*\d*)\),\((\d+\.*\d*,\d+\.*\d*)\)\)", cropout_command)
    if not matches:
        raise ValueError(f"Invalid cropout format: {cropout_command}")
    (hmin, hmax), (wmin, wmax) = _parse_pair(matches.groups())
    return Cropout((hmin, hmax), (wmin, wmax))


def parse_dropout(dropout_command: str) -> Dropout:
    matches = re.match(r"dropout\((\d+\.*\d*,\d+\.*\d*)\)", dropout_command)
    if not matches:
        raise ValueError(f"Invalid dropout format: {dropout_command}")
    keep_min, keep_max = [float(x) for x in matches.groups()[0].split(",")]
    return Dropout((keep_min, keep_max))




def parse_gaussian(gaussian_command: str) -> Gaussian_blur:
    matches = re.match(r"gaussian\((\d+\.*\d*,\d+\.*\d*)\)", gaussian_command)
    if not matches:
        raise ValueError(f"Invalid gaussian format: {gaussian_command}")
    kernel_str, sigma_str = matches.groups()[0].split(",")
    kernel = int(float(kernel_str))
    sigma = float(sigma_str)
    return Gaussian_blur(kernel, sigma)


def parse_jpeg(jpeg_command: str) -> JpegCompression:
    """
    Parse 'Jpeg' command to initialize a JpegCompression instance.
    The expected format is "Jpeg(yuv_keep_weights_1, yuv_keep_weights_2, yuv_keep_weights_3)".
    :param jpeg_command: Command string in the format of "Jpeg(16, 6, 6)"
    :return: An instance of JpegCompression
    """
    matches = re.match(r"Jpeg\((\d+\.*\d*),\s*(\d+\.*\d*),\s*(\d+\.*\d*)\)", jpeg_command)
    if not matches:
        raise ValueError(f"Invalid Jpeg format: {jpeg_command}")

    # Parse the yuv_keep_weights values
    yuv_keep_weights_1 = int(float(matches.groups()[0]))  # Y channel
    yuv_keep_weights_2 = int(float(matches.groups()[1]))  # U channel
    yuv_keep_weights_3 = int(float(matches.groups()[2]))  # V channel

    # Return the JpegCompression instance with the correct parameters
    return JpegCompression(device=device, yuv_keep_weights=(yuv_keep_weights_1, yuv_keep_weights_2, yuv_keep_weights_3))


def parse_s_and_p(sp_command: str) -> Salt_and_Pepper:
    matches = re.match(r"sp\((\d+\.*\d*)\)", sp_command)
    if not matches:
        raise ValueError(f"Invalid sp format: {sp_command}")
    ratio = float(matches.groups()[0])
    return Salt_and_Pepper(ratio)


def parse_gaussian_noise(gaussian_noise_command: str) -> Gaussian_Noise:
    matches = re.match(r"Gaussian_noise\((\d+\.*\d*,\d+\.*\d*)\)", gaussian_noise_command)
    if not matches:
        raise ValueError(f"Invalid Gaussian_noise format: {gaussian_noise_command}")
    mean_str, sigma_str = matches.groups()[0].split(",")
    mean = float(mean_str)
    sigma = float(sigma_str)
    return Gaussian_Noise(mean, sigma)





def parse_identity(command: str) -> Identity:
    matches = re.match(r"identity\s*(\(\s*\))?$", command.strip(), re.IGNORECASE)
    if not matches:
        raise ValueError(f"Invalid identity format: {command}")
    return Identity()


# Dispatcher
ParserReturn = Union[nn.Module, str]


def parse_noise_command(command: str) -> ParserReturn:
    c = command.replace(" ", "")
    if c.startswith("cropout"):
        return parse_cropout(c)
    if c.startswith("dropout"):
        return parse_dropout(c)
    if c.startswith("gaussian("):
        return parse_gaussian(c)
    if c.startswith("Jpeg"):
        return parse_jpeg(c)
    if c.startswith("sp("):
        return parse_s_and_p(c)
    if c.startswith("Gaussian_noise"):
        return parse_gaussian_noise(c)
    if c.startswith("identity"):
        return parse_identity(c)
    raise ValueError(f"Command not recognized: {command}")


# -----------------------------
# Argparse Action (optional for CLI)
# -----------------------------
class NoiseArgParser(argparse.Action):
    """Parses a list of noise spec strings into a list of layers or lists (composed layers)."""

    def __call__(self, parser, namespace, values, option_string=None):
        layers: List[Union[nn.Module, List[nn.Module], str]] = []
        for value in values:
            # Support composed noise: e.g., "Jpeg(70)+gaussian(5,1.2)"
            parts = value.split("+")
            sub_layers: List[ParserReturn] = [parse_noise_command(p) for p in parts if p]
            if len(sub_layers) > 1:
                layers.append(sub_layers)  # composed
            elif len(sub_layers) == 1:
                layers.append(sub_layers[0])
        setattr(namespace, self.dest, layers)


# -----------------------------
# Noiser module
# -----------------------------
class Noiser(nn.Module):
    def __init__(self, noise_layers: List[Union[nn.Module, List[nn.Module], str]], device: Union[str, torch.device], add_identity: bool = False):
        super().__init__()
        self.device = torch.device(device) if isinstance(device, str) else device
        self.noise_layers: List[nn.Module] = []

        if add_identity:
            self.noise_layers.append(Identity())

        for layer in noise_layers:
            if isinstance(layer, list):
                # composed noises run sequentially
                modules = []
                for sub in layer:
                    modules.append(self._placeholder_to_module(sub))
                self.noise_layers.append(nn.Sequential(*modules))
            else:
                self.noise_layers.append(self._placeholder_to_module(layer))

    def _placeholder_to_module(self, item: ParserReturn) -> nn.Module:
        if isinstance(item, str):
            raise ValueError(f"Unknown placeholder: {item}")
        return item

    def forward(self, encoded_and_cover: torch.Tensor) -> torch.Tensor:
        random_noise_layer = random.choice(self.noise_layers)
        # print("[Noiser] using:", random_noise_layer.__class__.__name__)
        return random_noise_layer(encoded_and_cover)


# -----------------------------
# Convenience builders
# -----------------------------

def parse_noise_list(noise_specs: List[str]) -> List[Union[nn.Module, List[nn.Module], str]]:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--noise", nargs="+", action=NoiseArgParser)
    # We fake parse known args by constructing argv-like list
    ns, _ = parser.parse_known_args(["--noise", *noise_specs])
    return getattr(ns, "noise")


def build_noiser(noise_specs: List[str], device: Union[str, torch.device] = "cpu", add_identity: bool = False) -> Noiser:
    layers = parse_noise_list(noise_specs)
    return Noiser(layers, device=device, add_identity=add_identity)


def apply_noise(encoded_and_cover: torch.Tensor, device: Union[str, torch.device], noise_specs: List[str], add_identity: bool = False) -> torch.Tensor:
    """Build a Noiser from specs and apply a random noise to the input tensor."""
    noiser = build_noiser(noise_specs=noise_specs, device=device, add_identity=add_identity)
    return noiser(encoded_and_cover)


# -----------------------------
# CLI
# -----------------------------

def _cli():
    p = argparse.ArgumentParser(description="Configure and preview Noiser from specs")
    p.add_argument("--noise", nargs="+", action=NoiseArgParser, required=True, help="Noise specs. Use quotes. Use '+' to compose.")
    p.add_argument("--device", default="cpu")
    p.add_argument("--add-identity", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="Do not run a forward pass; only print the chosen layer.")
    args = p.parse_args()

    noiser = Noiser(args.noise, device=args.device, add_identity=args.add_identity)
    print("Configured Noiser with", len(noiser.noise_layers), "candidate layer(s)")

    if not args.dry_run:
        # Create a dummy tensor to verify forward works. Adjust shape to match your model needs.
        x = torch.randn(1, 3, 224, 224, device=noiser.device)
        with torch.no_grad():
            y = noiser(x)
        print("Forward OK. Output shape:", tuple(y.shape))


if __name__ == "__main__":
    _cli()
