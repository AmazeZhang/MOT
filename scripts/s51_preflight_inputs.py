"""Small CPU-testable inputs to S51 asset export and the no-overlap smoke check."""


def count_fit_items(offsets, end):
    # Numpy comparisons return numpy.bool_, whose sum is not JSON serializable.
    return sum(bool(offsets[f] > offsets[f - 1]) for f in range(13, end + 1, 2))


def separated_smoke_boxes(boxes):
    import torch

    return boxes + 50 * torch.arange(len(boxes), device=boxes.device)[:, None]
