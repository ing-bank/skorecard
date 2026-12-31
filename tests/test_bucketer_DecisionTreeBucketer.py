import numpy as np
import pandas as pd
import pytest

from skorecard import datasets
from skorecard.bucketers import DecisionTreeBucketer


@pytest.fixture()
def df():
    """Generate dataframe."""
    return datasets.load_uci_credit_card(as_frame=True)


def test_transform(df):
    """Test that the correct shape is returned."""
    X = df[["LIMIT_BAL", "BILL_AMT1"]]
    y = df["default"]

    tbt = DecisionTreeBucketer(
        variables=["LIMIT_BAL", "BILL_AMT1"],
        dt_kwargs={"criterion": "entropy", "min_impurity_decrease": 0.001},
    )
    tbt.fit(X, y)

    assert tbt.transform(X).shape == X.shape


def test_running_twice(df):
    """Test that running same bucketer twice does not change the bins.

    Context is that OptimalBucketer wraps optbinning.OptimalBinning, which also does prebinning using a DecisionTree.
    It's a lot more work to extract from optbinning only the optimization algorithm, so we choose to
    feed to OptimalBucketer already pre-binned buckets.

    We need to make sure that running it twice doesn't change the buckets.
    """
    X = df[["LIMIT_BAL", "BILL_AMT1"]]
    y = df["default"]

    tbt = DecisionTreeBucketer(variables=["LIMIT_BAL", "BILL_AMT1"])
    tbt.fit(X, y)
    X_prebucketed = tbt.transform(X)

    tbt2 = DecisionTreeBucketer(variables=["LIMIT_BAL", "BILL_AMT1"])
    tbt2.fit(X_prebucketed, y)
    X_bucketed = tbt2.transform(X_prebucketed)

    assert X_prebucketed["BILL_AMT1"].value_counts().equals(X_bucketed["BILL_AMT1"].value_counts())

    # But what about using a different random_state?
    tbt3 = DecisionTreeBucketer(variables=["LIMIT_BAL", "BILL_AMT1"], random_state=1)
    tbt3.fit(X_prebucketed, y)
    X_bucketed = tbt3.transform(X_prebucketed)

    assert X_prebucketed["BILL_AMT1"].value_counts().equals(X_bucketed["BILL_AMT1"].value_counts())


def test_specials_filters(df):
    """Test that when adding specials,the binner performs as expected.

    Context: special values should be binned in their own bin.
    """
    X = df[["LIMIT_BAL", "BILL_AMT1"]]
    y = df["default"]

    specials = {"LIMIT_BAL": {"=50000": [50000], "in [20001,30000]": [20000, 30000]}}

    f = DecisionTreeBucketer._filter_specials_for_fit

    X_flt, y_flt = f(X["LIMIT_BAL"], y, specials=specials["LIMIT_BAL"])

    assert X_flt[X_flt.isin([20000, 30000, 50000])].shape[0] == 0
    assert y_flt.equals(y[~X["LIMIT_BAL"].isin([20000, 30000, 50000])])


def test_all_data_is_special(df):
    """Test that when all the data is in the special buckets, the code does not crash."""
    X = df[["LIMIT_BAL", "BILL_AMT1"]]
    y = df["default"]

    X["all_specials"] = pd.Series([999 for i in range(X.shape[0])])
    X["all_nans"] = pd.Series([np.nan for i in range(X.shape[0])])
    specials = {"all_specials": {"=999": [999]}}

    tbt = DecisionTreeBucketer(variables=["all_specials", "all_nans"], specials=specials)
    tbt.fit(X, y)
    X_prebucketed = tbt.transform(X)

    assert X_prebucketed["all_nans"].unique() == -1
    assert X_prebucketed["all_specials"].unique() == -3


def test_missing_default(df_with_missings) -> None:
    """Test that missing values are assigned to the right bucket."""
    X = df_with_missings
    y = df_with_missings["default"].values

    BUCK = DecisionTreeBucketer(variables=["LIMIT_BAL"], random_state=1)
    BUCK.fit(X, y)
    X["LIMIT_BAL_trans"] = BUCK.transform(X)["LIMIT_BAL"]

    missing_bucket = [f for f in BUCK.features_bucket_mapping_.get("LIMIT_BAL").labels.keys()][-1]
    assert BUCK.features_bucket_mapping_.get("LIMIT_BAL").labels[missing_bucket] == "Missing"
    assert X[np.isnan(X["LIMIT_BAL"])].shape[0] == X[X["LIMIT_BAL_trans"] == missing_bucket].shape[0]


def test_missing_manual(df_with_missings) -> None:
    """Test that missing values are assigned to the right bucket."""
    X = df_with_missings
    y = df_with_missings["default"].values

    bucketer = DecisionTreeBucketer(variables=["LIMIT_BAL"], random_state=1, missing_treatment={"LIMIT_BAL": 0})
    bucketer.fit(X, y)
    X["LIMIT_BAL_trans"] = bucketer.transform(X)["LIMIT_BAL"]

    assert X[np.isnan(X["LIMIT_BAL_trans"])]["LIMIT_BAL"].sum() == 0


def test_fit_ignores_nan_and_inf() -> None:
    """
    Infinite values are left out of the fit, just like missing values.
    """
    rng = np.random.default_rng(42)
    X = pd.DataFrame({"a": rng.normal(size=500)})
    y = (X["a"] + rng.normal(size=500) > 0).astype(int).values
    expected = DecisionTreeBucketer(max_n_bins=4, min_bin_size=0.05).fit(X, y)

    X_extra = pd.concat([X, pd.DataFrame({"a": [np.nan, np.inf, -np.inf]})], ignore_index=True)
    y_extra = np.append(y, [1, 0, 1])
    result = DecisionTreeBucketer(max_n_bins=4, min_bin_size=0.05).fit(X_extra, y_extra)

    assert len(expected.features_bucket_mapping_.get("a").map) > 0
    assert result.features_bucket_mapping_.get("a").map == expected.features_bucket_mapping_.get("a").map


@pytest.mark.parametrize("values", [[1.0, np.nan, np.inf, -np.inf], ["x", None, np.inf, -np.inf]])
def test_filter_na_for_fit(values) -> None:
    """
    Missing and infinite values are filtered, for numeric and object columns.
    """
    X, y = DecisionTreeBucketer()._filter_na_for_fit(pd.Series(values), np.array([1, 0, 0, 0]))
    assert X.tolist() == values[:1]
    assert y.tolist() == [1]


def test_bucket_table_passthrough_keeps_missings() -> None:
    """
    Missing values stay in the bucket table when missing_treatment is passthrough.
    """
    X = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0] * 25 + [np.nan] * 7})
    y = np.array([0, 0, 1, 1] * 25 + [1] * 7)
    bucketer = DecisionTreeBucketer(max_n_bins=2, missing_treatment="passthrough").fit(X, y)

    assert bucketer.bucket_table("a")["Count"].sum() == len(X)
