"""Save XGBoost models inside joblib files in XGBoost's portable model format.

The default pickle stores an internal memory snapshot, which can fail to load on
another operating system. Importing this module changes how Boosters are saved.
"""
import xgboost as xgb


def restore_booster(raw):
    booster = xgb.Booster()
    booster.load_model(bytearray(raw))
    return booster


def _reduce(booster):
    return restore_booster, (bytes(booster.save_raw(raw_format="ubj")),)


xgb.Booster.__reduce__ = _reduce
