"""Unit & pipeline tests for Campaign Finance Causal Analysis."""

import glob
import os
import re
import numpy as np
from scripts.preprocessing import DonorDeduplicator
from scripts.utils import (
    compute_standardized_mean_difference,
    epanechnikov_kernel,
    generate_synthetic_election_and_voting_data,
    load_config,
    triangular_kernel,
    uniform_kernel,
)

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def test_kernels_and_smd():
    u = np.array([-1.5, -0.5, 0.0, 0.5, 1.5])
    assert np.allclose(triangular_kernel(u), [0.0, 0.5, 1.0, 0.5, 0.0])
    assert np.allclose(epanechnikov_kernel(u), [0.0, 0.5625, 0.75, 0.5625, 0.0])
    assert np.allclose(uniform_kernel(u), [0.0, 0.5, 0.5, 0.5, 0.0])

    treated = np.array([10.0, 12.0, 14.0])
    control = np.array([4.0, 6.0, 8.0])
    assert abs(compute_standardized_mean_difference(treated, control) - 3.0) < 1e-6


def test_donor_deduplicator_and_synthetic_data():
    assert DonorDeduplicator.clean_name("John A. Smith Jr.") == "JOHN A SMITH"
    assert DonorDeduplicator.clean_name("") == ""

    leg, contrib, votes = generate_synthetic_election_and_voting_data(
        n_legislators=60, n_bills_per_industry=4, random_seed=42
    )
    assert len(leg) == 60
    assert not contrib.empty and not votes.empty


def test_config_and_sql_valid():
    cfg = load_config()
    assert isinstance(cfg, dict) and len(cfg) > 0
    for sf in glob.glob(os.path.join(REPO_ROOT, "sql", "*.sql")):
        txt = open(sf, encoding="utf-8").read()
        assert txt.count("(") == txt.count(")")
        assert re.search(r"\b(CREATE|SELECT|WITH)\b", txt.upper())
