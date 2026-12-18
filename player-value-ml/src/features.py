import numpy as np
import pandas as pd
from pathlib import Path
from catboost import CatBoostRegressor
from sklearn.base import BaseEstimator, TransformerMixin, RegressorMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

BIG6 = ["Arsenal", "Chelsea", "Liverpool", "Manchester City",
        "Manchester United", "Tottenham Hotspur"]

def _find_root():
    return Path(__file__).resolve().parents[1]


ROOT = _find_root()
def find_source():
    for cand in (ROOT / "data" / "raw" / "final.xlsx", ROOT / "final.xlsx"):
        if cand.exists():
            return cand
    raise FileNotFoundError(
        "final.xlsx не найден: положите его в data/raw/ — см. README")


SRC = find_source()


def load_season(path, sheet):
    df = pd.read_excel(path, sheet_name=sheet)
    df["season"] = sheet
    return df


def primary_pos(p):
    p = str(p).strip().upper()
    if p.startswith('GK'): return 'GK'
    if p.startswith(('CB', 'LB', 'RB', 'DF', 'LWB', 'RWB')): return 'DF'
    if p.startswith(('DM', 'CM', 'AM', 'MF', 'LM', 'RM')): return 'MF'
    if p.startswith(('ST', 'CF', 'LW', 'RW', 'FW', 'LWF', 'RWF')): return 'FW'
    return 'Other'

AGE_BINS = [0, 21, 25, 29, 33, 99]
AGE_LABELS = ["17-21", "22-25", "26-29", "30-33", "34+"]
AGE_PEAK = (22, 29)
MINUTES_CAP = 2500

# Полный набор (план ПР2): 22 числовых + 3 категориальных
NUM_FULL = ["Age", "contract_years_left", "mp", "minutes_capped",
            "xg_xa_productivity", "chances_created", "big_chances_created",
            "dribbles_attempted", "successful_crosses", "pass_accuracy",
            "accurate_passes", "accurate_long_balls", "tackles", "interceptions",
            "clearances", "duels_won", "saves", "save_pct", "goals_prevented",
            "is_english", "is_gk", "age_peak_flag"]
CAT_FULL = ["position_group", "club_tier", "age_group"]

# «Сырой» набор для оценки пользы новых признаков (без инжиниринга ПР2)
NUM_RAW = ["Age", "min", "mp", "gls", "ast", "xg", "xA", "pass_accuracy",
           "accurate_passes", "accurate_long_balls", "chances_created",
           "big_chances_created", "dribbles_attempted", "successful_crosses",
           "tackles", "interceptions", "clearances", "duels_won", "saves",
           "save_pct", "goals_prevented", "crdy", "crdr", "is_english",
           "contract_years_left", "is_gk"]
CAT_RAW = ["position", "club"]


def _to_df(X):
    return X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)


def clean(df):
    df = df.copy()
    df = df.drop_duplicates(subset=["player"])
    num = [c for c in df.columns
           if c not in ("player", "club", "position", "season")]
    df[num] = df[num].apply(pd.to_numeric, errors="coerce")
    df["position"] = df["position"].astype(str)
    df["club"] = df["club"].astype(str)
    df["club_main"] = df["club"].str.split("/").str[0].str.strip()
    return df

def add_features(df):
    df = _to_df(df).copy()
    df["pos_main"] = df["position"].apply(primary_pos)   # группировка ПР2
    df["position_group"] = df["pos_main"]
    df["age_group"] = pd.cut(df["Age"], AGE_BINS, labels=AGE_LABELS).astype(str)
    df["age_peak_flag"] = df["Age"].between(*AGE_PEAK).astype(int)   # H3
    df["minutes_capped"] = df["min"].clip(upper=MINUTES_CAP)         # насыщение
    df["xg_xa_productivity"] = df["xg"] + df["xA"]                   # H5
    return df


class ClubTierTransformer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        df = _to_df(X)
        if y is None:
            raise ValueError("ClubTierTransformer требует y при fit")
        yv = np.asarray(y, dtype=float)
        self.league_med_ = float(np.median(yv))
        self.club_med_ = pd.Series(yv, index=df.index).groupby(df["club_main"]).median()
        tiers = {}
        for club, m in self.club_med_.items():
            if club in BIG6:
                tiers[club] = "top6"
            else:
                tiers[club] = "middle" if m >= self.league_med_ else "bottom"
        self.tiers_ = tiers
        return self

    def transform(self, X):
        df = _to_df(X).copy()
        df["club_tier"] = df["club_main"].map(self.tiers_).fillna("middle")
        return df


class RuleMedian(BaseEstimator, RegressorMixin):
    def fit(self, X, y=None):
        df = _to_df(X)
        yv = np.asarray(y, dtype=float)
        tier = df["club_tier"].astype(str)
        pos = df["position_group"].astype(str)
        peak = df["age_peak_flag"].astype(str)
        cell = tier + "|" + pos + "|" + peak
        ys = pd.Series(yv, index=df.index)   # индекс от df, см. ClubTierTransformer
        self.cell_ = ys.groupby(cell).median().to_dict()
        self.tp_ = ys.groupby(tier + "|" + pos).median().to_dict()
        self.pg_ = ys.groupby(pos).median().to_dict()
        self.glob_ = float(np.median(yv))
        return self

    def predict(self, X):
        df = _to_df(X)
        tier = df["club_tier"].astype(str)
        pos = df["position_group"].astype(str)
        peak = df["age_peak_flag"].astype(str)
        cell = tier + "|" + pos + "|" + peak
        tp = tier + "|" + pos
        vals = []
        for c, t, pg in zip(cell, tp, pos):
            if c in self.cell_:
                vals.append(self.cell_[c])
            elif t in self.tp_:
                vals.append(self.tp_[t])
            elif pg in self.pg_:
                vals.append(self.pg_[pg])
            else:
                vals.append(self.glob_)
        return np.asarray(vals)


# пайплайны
def _prep(num_cols, cat_cols):
    num = Pipeline([("impute", SimpleImputer(strategy="median")),
                    ("scale", StandardScaler())])
    cat = OneHotEncoder(handle_unknown="ignore")
    return ColumnTransformer([("num", num, num_cols), ("cat", cat, cat_cols)])


def make_pipeline(model, num_cols=NUM_FULL, cat_cols=CAT_FULL, engineered=True):
    steps = []
    if engineered:
        steps.append(("features", FunctionTransformer(add_features)))
        steps.append(("tier", ClubTierTransformer()))
    steps.append(("prep", _prep(num_cols, cat_cols)))
    steps.append(("model", model))
    return Pipeline(steps)


def make_rule_pipeline():
    return Pipeline([("features", FunctionTransformer(add_features)),
                     ("tier", ClubTierTransformer()),
                     ("model", RuleMedian())])


class ColumnSelector(BaseEstimator, TransformerMixin):

    def __init__(self, columns):
        self.columns = columns

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return _to_df(X)[self.columns]


def make_cat_pipeline(model, num_cols=NUM_FULL, cat_cols=CAT_FULL,
                      engineered=True):
    steps = []
    if engineered:
        steps.append(("features", FunctionTransformer(add_features)))
        steps.append(("tier", ClubTierTransformer()))
    steps.append(("select", ColumnSelector(list(num_cols) + list(cat_cols))))
    steps.append(("model", model))
    return Pipeline(steps)


def build_frame(path_or_df, sheet=None):
    if isinstance(path_or_df, pd.DataFrame):
        raw = path_or_df
    elif str(path_or_df).endswith((".xlsx",)):
        raw = load_season(path_or_df, sheet)      # + season (ПР2)
    else:
        raw = pd.read_csv(path_or_df)
    frame = add_features(clean(raw))
    if "market_value_mln" in frame.columns:
        frame["log_value"] = np.log1p(frame["market_value_mln"])  # целевая (ПР2)
    return frame


def raw_X(frame):
    drop = [c for c in ("market_value_mln", "log_value", "season")
            if c in frame.columns]
    return frame.drop(columns=drop)


class PreSteps:
    def __init__(self, pipeline):
        self.steps = pipeline.steps[:-1]

    def transform(self, X):
        for _, step in self.steps:
            X = step.transform(X)
        return X


class CatBoostFix(CatBoostRegressor):
    def __init__(self, **params):
        self._cat = params.pop("cat_features", None)
        super().__init__(**params)

    def get_params(self, deep=True):
        p = dict(super().get_params())
        p["cat_features"] = getattr(self, "_cat", None)
        return p

    def set_params(self, **params):
        if "cat_features" in params:
            self._cat = params.pop("cat_features")
        super().set_params(**params)
        return self

    def fit(self, X, y=None, **kw):
        return super().fit(X, y, cat_features=self._cat, **kw)


def _fmt_value(v):
    if isinstance(v, str):
        return v
    f = float(v)
    return f"{f:g}" if abs(f - round(f)) < 1e-9 else f"{f:.2f}"


def shap_top3(pipeline, frame):
    from catboost import Pool
    pre = PreSteps(pipeline)
    cat = pipeline.steps[-1][1]
    X = pre.transform(raw_X(frame))
    shap = cat.get_feature_importance(Pool(X, cat_features=[c for c in CAT_FULL + CAT_RAW
                                                      if c in X.columns]),
                                      type="ShapValues")
    reasons = []
    for i in range(len(X)):
        s = shap[i, :-1]
        top = np.argsort(-np.abs(s))[:3]
        reasons.append([f"{X.columns[j]}={_fmt_value(X.iloc[i, j])} ({s[j]:+.2f})"
                        for j in top])
    return reasons, X
