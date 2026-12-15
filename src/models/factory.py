"""Single place that maps an -a/--architecture name to a constructed model.

Used by both train.py and test.py so the two can never disagree on constructor
arguments (which would make a checkpoint fail to load).

    AHT       AHTModel()                                         baseline
    PACT      PACTModel(M, N, G)                                 SAR-PACT
    PACT_EGH  PACTModel(dataset, M, N, G, latent_dct, grps)      SAR-PACT+
"""
import importlib

ARCHITECTURES = ("AHT", "PACT", "PACT_EGH")


def get_model_module(architecture):
    if architecture not in ARCHITECTURES:
        raise ValueError(f"Unknown architecture: {architecture}")
    return importlib.import_module(f".{architecture}", "src.models")


def get_model_class(architecture):
    module = get_model_module(architecture)
    return module.AHTModel if architecture == "AHT" else module.PACTModel


def build_model(architecture, dataset, groups=8, latent_dct=False, latent_dct_grps=1, M=None, N=None):
    model_class = get_model_class(architecture)
    if architecture == "PACT":
        return model_class(
            M=320 if M is None else M,
            N=192 if N is None else N,
            G=groups,
        )
    if architecture == "PACT_EGH":
        return model_class(
            dataset=dataset,
            M=320 if M is None else M,
            N=192 if N is None else N,
            G=groups,
            latent_dct=latent_dct,
            latent_dct_grps=latent_dct_grps,
        )
    return model_class(
        **({} if M is None else {"M": M}),
        **({} if N is None else {"N": N}),
    )
