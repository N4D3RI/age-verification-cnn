"""Shape and range tests for the network. Random weights, so nothing downloads."""
import numpy as np
import pytest

from train_age_model import create_model


@pytest.fixture(scope="module")
def model():
    return create_model((224, 224, 3), weights=None)


def test_one_output_per_photo(model):
    assert model.output_shape == (None, 1)


def test_predicted_age_is_never_negative(model):
    photos = np.random.default_rng(0).random((2, 224, 224, 3), dtype="float32")
    assert (model.predict(photos, verbose=0) >= 0).all()


def test_backbone_is_trainable(model):
    assert model.layers[0].trainable
