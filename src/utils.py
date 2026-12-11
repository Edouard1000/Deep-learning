from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.model_selection import KFold, RepeatedKFold, cross_val_score, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import ParameterSampler
from sklearn.base import clone
from sklearn.metrics import make_scorer
from sklearn.model_selection import ( GridSearchCV, RandomizedSearchCV, KFold)
from sklearn.metrics import make_scorer

from itertools import combinations

import pandas as pd
import numpy as np
import torch 


from scipy.stats import loguniform, uniform, randint
from tqdm.auto import tqdm
from tqdm_joblib import tqdm_joblib
from sklearn.model_selection import ParameterGrid
from math import comb

def rw_rmse(y_true, y_pred):
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    w = 1 + y_true / 0.1
    return np.sqrt(np.sum(w * (y_true - y_pred)**2) / np.sum(w))


def evaluate_feature_selection_cv(X, y, model, selected_features, print_results=False):

    X_selected = X[selected_features]

    scorer = make_scorer(rw_rmse, greater_is_better=False)
    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    scores = cross_val_score(
        model,
        X_selected,
        y.values.ravel(),
        cv=kf,
        scoring=scorer
    )
    if print_results:
        print("Selected features:")
        for feature in selected_features:
            print("-", feature)

        print("----------------------------------")
        print("RW-RMSE per fold:", -scores)
        print(f"Mean RW-RMSE: {-scores.mean():.5f}")

    return -scores.mean()


def evaluate_sfs(X, y, model, direction="forward", n_features=6):

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    scorer = make_scorer(rw_rmse, greater_is_better=False)

    selector = SequentialFeatureSelector(
        model,
        n_features_to_select=n_features,
        direction=direction,
        scoring=scorer,
        cv=kf,
        n_jobs=-1
    )

    pipeline = make_pipeline(
        selector,
        model
    )

    # Nested cross-validation
    scores = cross_val_score(
        pipeline,
        X,
        np.asarray(y).ravel(),
        cv=kf,
        scoring=scorer,
        verbose=1
    )

    pipeline.fit(X, np.asarray(y).ravel())

    selected_features = X.columns[
        pipeline.named_steps["sequentialfeatureselector"].get_support()
    ].tolist()

    print("Direction:", direction)
    print("Selected features:", selected_features)
    print("RW-RMSE per fold:", -scores)
    print(f"Mean RW-RMSE: {-scores.mean():.5f}")
    print("----------------------------------")

    return -scores.mean(), selected_features, pipeline


##########
# PART 2 #
##########

def tune_model(
    X, 
    y, 
    model, 
    param_grid, 
    selected_features, 
    search_type="random", 
    n_iter=40, 
    print_results=True
):

    X = X[selected_features]

    y = np.asarray(y).ravel()

    scorer = make_scorer(rw_rmse, greater_is_better=False)
    kf = RepeatedKFold(n_repeats=2, n_splits=5, random_state=42)

    if search_type == "grid":

        grid = GridSearchCV(
            model,
            param_grid,
            scoring=scorer,
            cv=kf,
            n_jobs=-1,
            return_train_score=True,
            refit=True,
            verbose=1
        )

    elif search_type == "random":

        grid = RandomizedSearchCV(
            model,
            param_grid,
            scoring=scorer,
            cv=kf,
            n_iter=n_iter,
            random_state=42,
            n_jobs=-1,
            return_train_score=True,
            refit=True,
            verbose=0
        )


    if search_type == "grid":
        n_candidates = len(ParameterGrid(param_grid))
    else:
        n_candidates = n_iter

    n_fits = n_candidates * kf.get_n_splits()

    with tqdm_joblib(
        total=n_fits,
        desc="Hyperparameter tuning",
        unit="fit",
        dynamic_ncols=True,
        leave=True
    ):
        grid.fit(X, y)

    if print_results:
        i = grid.best_index_
        print("Best hyperparameters:")
        print(grid.best_params_)

        print(f"Best validation RW-RMSE: {-grid.best_score_:.5f} "
              f"(± {grid.cv_results_['std_test_score'][i]:.5f})")
        print(f"Mean train RW-RMSE:      {-grid.cv_results_['mean_train_score'][i]:.5f}")

    return grid

def exhaustive_feature_selection(
    X,
    y,
    model,
    make_preprocessor,
    n_features=6,
    cv=5,
    n_jobs=-1
):

    features = X.columns.tolist()
    y = np.asarray(y).ravel()

    scorer = make_scorer(rw_rmse, greater_is_better=False)

    kfold = KFold(
        n_splits=cv,
        shuffle=True,
        random_state=42
    )

    best_score = np.inf
    best_features = None
    results = []

    for subset in tqdm(
        combinations(features, n_features),
        total=comb(len(features), n_features),
        desc="Exhaustive feature selection"
    ):

        subset = list(subset)

        pipeline = make_pipeline(
            make_preprocessor(subset),
            model
        )

        scores = cross_val_score(
            pipeline,
            X,
            y,
            scoring=scorer,
            cv=kfold,
            n_jobs=n_jobs
        )

        mean_score = -np.mean(scores)

        results.append({
            "features": subset,
            "rw_rmse": mean_score,
            "std": np.std(scores)
        })

        if mean_score < best_score:

            best_score = mean_score
            best_features = subset

    results = pd.DataFrame(results)
    results = results.sort_values("rw_rmse").reset_index(drop=True)

    return best_features, best_score, results

def check_edges(search, param_grid, tol=0.05):
    best_params = search.best_params_
    to_print = []

    for key, val in param_grid.items():
        best_param = best_params.get(key)

        if type(val).__module__.startswith("scipy.stats"):
                    islog = val.dist.name == "loguniform"
        else: 
            islog = False
        
        if type(val).__module__.startswith("scipy.stats"):
            a, b = val.support()

            if islog:
                r = (np.log(best_param) - np.log(a)) / (np.log(b) - np.log(a))
            else: 
                r = (best_param - a) / (b - a)

            if r < tol or r > 1 - tol:
                to_print.append((key, best_param, "lower" if r < tol else "upper"))
        else:
            nums = [x for x in val if not isinstance(x, bool)]
            if len(nums) > 0:
                to_print.append((key, best_param, "lower" if best_param == min(nums) else "upper"))

    if to_print:
        print("Warning: Best hyperparameters are at the edge of the search space:")
        for key, best_param, edge in to_print:
            print(f"  {key}: {best_param} ({edge} edge)")
    else:
        print("All good with edges")

def narrow_grid(
    search, 
    param_grid, 
    top_k=10, 
    pad=0.25
):
    res = pd.DataFrame(search.cv_results_).sort_values("mean_test_score", ascending=False).head(top_k)
    top_params = res["params"].tolist()
    new_param_grid = {}

    for key, val in param_grid.items():
        if type(val).__module__.startswith("scipy.stats"):
            a, b = val.support()
            best_vals = [params[key] for params in top_params]
            lo = min(best_vals)
            hi = max(best_vals)

            if val.dist.name == "loguniform":
                lo, hi = np.log(lo), np.log(hi)
                p = max(pad * (hi - lo), 0.05 * (np.log(b) - np.log(a)))

                new_lo = np.exp(lo - p)
                new_hi = np.exp(hi + p)

                new_lo = max(new_lo, a)
                new_hi = min(new_hi, b)

                new_param_grid[key] = loguniform(new_lo, new_hi)
            
            elif val.dist.name == "uniform":
                p = max(pad * (hi - lo), 0.05 * (b - a))
                new_lo = lo - p
                new_hi = hi + p

                new_lo = max(new_lo, a)
                new_hi = min(new_hi, b)

                new_param_grid[key] = uniform(new_lo, new_hi - new_lo)

            else:
                p = max(1, int(round(pad * (hi - lo))))

                new_lo = lo - p
                new_hi = hi + p

                new_lo = max(new_lo, a)
                new_hi = min(new_hi, b)

                new_param_grid[key] = randint(new_lo, new_hi + 1)
        
        elif isinstance(val, list):
            best_vals = [params[key] for params in top_params]
            keep = []

            for v in val:
                if v in best_vals:
                    keep.append(v)

            
            new_param_grid[key] = keep
        else:
            new_param_grid[key] = val
    return new_param_grid

def tune_model_two_stage(
    X, 
    y, 
    model, 
    param_grid, 
    selected_features, 
    n_iter_wide=200,
    n_iter_narrow=100,
    top_k=10,
    pad=0.25,
    search_type="random", 
    print_results=True
):
    print("--- Stage 1: Wide search ---\n")
    search1 = tune_model(
        X, 
        y, 
        model, 
        param_grid, 
        selected_features, 
        search_type=search_type, 
        n_iter=n_iter_wide,
        print_results=print_results
    )

    check_edges(search1, param_grid)

    narrow_param_grid = narrow_grid(search1, param_grid, top_k=top_k, pad=pad)

    print("\n--- Stage 2: Narrow search ---\n")
    print("Narrowed parameter grid:")

    for key, values in narrow_param_grid.items():
        if type(values).__module__.startswith("scipy.stats"):
            a, b = values.support()
            print(f"  {key}: {a:.4g} to {b:.4g}")
        else:
            print(f"  {key}: {values}")
            
    search2 = tune_model(
        X, 
        y, 
        model, 
        narrow_param_grid, 
        selected_features, 
        search_type=search_type, 
        n_iter=n_iter_narrow,
        print_results=print_results
    )

    best = search2 if search2.best_score_ > search1.best_score_ else search1
    return best

def show_results(search, name, selected_features=None, model_results=None):
    df = pd.DataFrame(search.cv_results_)

    df["train_error"] = -df["mean_train_score"]
    df["val_error"] = -df["mean_test_score"]

    show =  (
        df[
            [
                "train_error",
                "val_error",
                "std_test_score"
            ]
        ].sort_values("val_error").reset_index(drop=True).head(10))

    print(f"\nTop 10 {name} results:")
    print(show)

    if selected_features is not None:
        model_results[name] = {
            "model": search.best_estimator_,
            "features": selected_features,
            "params": search.best_params_,
            "val_error": -search.best_score_,
            "train_error": -search.cv_results_["mean_train_score"][search.best_index_],
            "std": search.cv_results_["std_test_score"][search.best_index_]
        }

from pathlib import Path

def show_results(
    search,
    name,
    selected_features=None,
    csv_path="model_results.csv"
):
    df = pd.DataFrame(search.cv_results_)

    df["train_error"] = -df["mean_train_score"]
    df["val_error"] = -df["mean_test_score"]

    show = (
        df[
            [
                "train_error",
                "val_error",
                "std_test_score"
            ]
        ].sort_values("val_error").reset_index(drop=True).head(10)
    )

    print(f"\nTop 10 {name} results:")
    print(show)

    if selected_features is not None:

        result = {
            "model": name,
            "features": list(selected_features),
            "params": search.best_params_,
            "val_error": -search.best_score_,
            "train_error": -search.cv_results_["mean_train_score"][search.best_index_],
            "std": search.cv_results_["std_test_score"][search.best_index_]
        }

        pd.DataFrame([result]).to_csv(
            csv_path,
            mode="a",
            header=not Path(csv_path).exists(),
            index=False
        )


##########
# PART 3 #
##########

def rw_mse_loss(outputs, labels):

    weights = 1 + labels / 0.1

    squared_errors = (outputs - labels)**2

    loss = torch.sum(weights * squared_errors) / torch.sum(weights)

    return loss

def tune_cnn(images, y, data_dir, kf, param_grid, model, random_state=42):

    candidates = ParameterGrid(param_grid)

    results = []

    for params in tqdm(candidates, desc="CNN tuning"):

        train_errors = []
        val_errors = []

        for train_idx, val_idx in kf.split(images):

            torch.manual_seed(random_state)

            images_train = images[train_idx]
            images_val = images[val_idx]

            y_train = y[train_idx]
            y_val = y[val_idx]

            cnn = model(**params)

            cnn.fit(images_train, y_train, data_dir)

            y_pred_train = cnn.predict(images_train, data_dir)
            y_pred_val = cnn.predict(images_val, data_dir)

            train_errors.append(rw_rmse(y_train, y_pred_train))
            val_errors.append(rw_rmse(y_val, y_pred_val))

        results.append({
            "params": params,
            "mean_train_score": np.mean(train_errors),
            "mean_test_score": np.mean(val_errors),
            "std_test_score": np.std(val_errors)
        })

    results = pd.DataFrame(results)

    return results.sort_values("mean_test_score").reset_index(drop=True)

def tune_model_part3(
    folds_data,
    model,
    param_grid,
    n_iter=200
):

    candidates = ParameterSampler(
        param_grid,
        n_iter=n_iter,
        random_state=42
    )

    results = []

    for params in tqdm(candidates, desc="Hyperparameter tuning"):

        train_errors = []
        val_errors = []

        for fold in folds_data:

            estimator = clone(model)
            estimator.set_params(**params)

            estimator.fit(fold["X_train_combined"], fold["y_train"])

            y_pred_train = estimator.predict(fold["X_train_combined"])
            y_pred_val = estimator.predict(fold["X_val_combined"])

            train_errors.append(rw_rmse(fold["y_train"], y_pred_train))
            val_errors.append(rw_rmse(fold["y_val"], y_pred_val))

        results.append({
            "params": params,
            "mean_train_score": np.mean(train_errors),
            "mean_test_score": np.mean(val_errors),
            "std_test_score": np.std(val_errors)
        })

    results = pd.DataFrame(results)

    return results.sort_values("mean_test_score").reset_index(drop=True)

