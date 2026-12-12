"""Ứng dụng thực nghiệm mô hình dự báo doanh số game từ tuần 6."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


FEATURES = ["Platform", "Year", "Genre", "Publisher"]
TARGET = "Global_Sales"
MIN_PUBLISHER_GAMES = 20


def build_pipeline(estimator: object) -> Pipeline:
    """Preprocess features inside each CV fold to avoid data leakage."""
    numeric = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=10)),
        ]
    )
    preprocess = ColumnTransformer(
        [
            ("year", numeric, ["Year"]),
            ("categories", categorical, ["Platform", "Genre", "Publisher"]),
        ]
    )
    return Pipeline([("preprocess", preprocess), ("model", estimator)])


def build_log_target_model(estimator: object) -> TransformedTargetRegressor:
    return TransformedTargetRegressor(
        regressor=build_pipeline(estimator),
        func=np.log1p,
        inverse_func=np.expm1,
    )


def get_search_configs() -> dict[str, tuple[object, dict[str, list[object]]]]:
    return {
        "Linear Regression": (LinearRegression(), {}),
        "Ridge Regression": (
            Ridge(),
            {"regressor__model__alpha": [0.1, 1.0, 10.0, 50.0]},
        ),
        "Lasso Regression": (
            Lasso(max_iter=10000),
            {"regressor__model__alpha": [0.0001, 0.001, 0.01, 0.1]},
        ),
        "Random Forest": (
            RandomForestRegressor(random_state=42, n_jobs=1),
            {
                "regressor__model__n_estimators": [100, 200],
                "regressor__model__max_depth": [10, None],
                "regressor__model__min_samples_leaf": [1, 5],
            },
        ),
        "Gradient Boosting": (
            GradientBoostingRegressor(random_state=42),
            {
                "regressor__model__n_estimators": [100, 200],
                "regressor__model__learning_rate": [0.05, 0.1],
                "regressor__model__max_depth": [3, 5],
            },
        ),
    }


def tune_models(
    X: pd.DataFrame, y: pd.Series
) -> dict[str, GridSearchCV]:
    searches: dict[str, GridSearchCV] = {}
    for name, (estimator, params) in get_search_configs().items():
        search = GridSearchCV(
            estimator=build_log_target_model(estimator),
            param_grid=params,
            cv=3,
            scoring="neg_root_mean_squared_error",
            n_jobs=-1,
            refit=True,
        )
        search.fit(X, y)
        searches[name] = search
        print(f"Đã tối ưu xong: {name}")
    return searches


def calculate_metrics(y_true: pd.Series, predictions: np.ndarray) -> dict[str, float]:
    return {
        "MAE": mean_absolute_error(y_true, predictions),
        "RMSE": np.sqrt(mean_squared_error(y_true, predictions)),
        "R2": r2_score(y_true, predictions),
    }


def evaluate_models(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> tuple[pd.DataFrame, dict[str, GridSearchCV]]:
    models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(),
        "Lasso Regression": Lasso(max_iter=10000),
        "Random Forest": RandomForestRegressor(random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(random_state=42),
    }
    results: list[dict[str, object]] = []
    for name, estimator in models.items():
        model = build_pipeline(estimator)
        model.fit(X_train, y_train)
        results.append(
            {
                "Model": name,
                "Giai đoạn": "Mặc định",
                "CV_RMSE": np.nan,
                **calculate_metrics(y_test, model.predict(X_test)),
            }
        )

    searches = tune_models(X_train, y_train)
    for name, search in searches.items():
        results.append(
            {
                "Model": name,
                "Giai đoạn": "Tối ưu log1p",
                "CV_RMSE": -search.best_score_,
                **calculate_metrics(y_test, search.predict(X_test)),
            }
        )
    return pd.DataFrame(results).sort_values("RMSE"), searches


def chronological_split(
    data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    known_years = sorted(data["Year"].dropna().unique())
    if len(known_years) < 5:
        raise ValueError("Không đủ các năm hợp lệ để tạo tập kiểm tra theo thời gian.")
    split_index = min(max(int(len(known_years) * 0.8), 1), len(known_years) - 1)
    cutoff_year = float(known_years[split_index - 1])
    dated = data.loc[data["Year"].notna()]
    train = dated.loc[dated["Year"] <= cutoff_year]
    test = dated.loc[dated["Year"] > cutoff_year]
    if train.empty or test.empty:
        raise ValueError("Không thể tạo tập train/test theo thời gian từ cột Year.")
    return train, test, cutoff_year


def summarize_publishers(data: pd.DataFrame) -> pd.DataFrame:
    publisher_data = data.assign(
        Publisher=data["Publisher"].fillna("Unknown").astype(str),
        IsMillionSeller=data[TARGET] >= 1.0,
    )
    summary = (
        publisher_data.groupby("Publisher", dropna=False)
        .agg(
            Game_Count=(TARGET, "size"),
            Median_Global_Sales=(TARGET, "median"),
            Mean_Global_Sales=(TARGET, "mean"),
            Share_At_Least_1M=("IsMillionSeller", "mean"),
        )
        .loc[lambda result: result["Game_Count"] >= MIN_PUBLISHER_GAMES]
        .sort_values(["Median_Global_Sales", "Game_Count"], ascending=[False, False])
        .reset_index()
    )
    return summary


def publisher_scenario(
    data: pd.DataFrame, model: TransformedTargetRegressor
) -> pd.DataFrame:
    latest_year = float(data["Year"].max())
    recent = data.loc[data["Year"] >= latest_year - 4]
    if recent.empty:
        raise ValueError("Không có dữ liệu năm hợp lệ để lập tình huống publisher.")
    publisher_counts = (
        recent["Publisher"].fillna("Unknown").astype(str).value_counts().head(10)
    )
    platform = recent["Platform"].mode(dropna=True).iloc[0]
    genre = recent["Genre"].mode(dropna=True).iloc[0]
    scenario_year = float(recent["Year"].mode(dropna=True).iloc[0])
    scenario = pd.DataFrame(
        {
            "Platform": platform,
            "Year": scenario_year,
            "Genre": genre,
            "Publisher": publisher_counts.index,
        }
    )
    predictions = model.predict(scenario)
    return (
        pd.DataFrame(
            {
                "Publisher": publisher_counts.index,
                "Historical_Game_Count": publisher_counts.values,
                "Scenario_Platform": platform,
                "Scenario_Genre": genre,
                "Scenario_Year": scenario_year,
                "Predicted_Global_Sales_Millions": predictions,
            }
        )
        .sort_values("Predicted_Global_Sales_Millions", ascending=False)
        .reset_index(drop=True)
    )


def load_data(data_path: Path) -> pd.DataFrame:
    data = pd.read_csv(data_path)
    required = set(FEATURES + [TARGET])
    missing_columns = required.difference(data.columns)
    if missing_columns:
        raise ValueError(f"Thiếu cột bắt buộc trong CSV: {', '.join(sorted(missing_columns))}")

    data["Year"] = pd.to_numeric(data["Year"], errors="coerce")
    data[TARGET] = pd.to_numeric(data[TARGET], errors="coerce")
    data = data.dropna(subset=[TARGET]).copy()
    if data.empty:
        raise ValueError("Không còn dòng dữ liệu có Global_Sales hợp lệ.")
    if (data[TARGET] < 0).any():
        raise ValueError("Global_Sales phải không âm để sử dụng phép biến đổi log1p.")
    return data


def run(data_path: Path, output_dir: Path) -> None:
    data = load_data(data_path)
    X = data[FEATURES].copy()
    y = data[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    print(f"Dữ liệu: {len(data):,} dòng; {data['Publisher'].nunique(dropna=True):,} publisher.")
    print(f"Year thiếu: {data['Year'].isna().sum():,}; Publisher thiếu: {data['Publisher'].isna().sum():,}.")
    print("\nĐÁNH GIÁ NGẪU NHIÊN 80/20 (doanh số tính bằng triệu bản)")
    random_results, _ = evaluate_models(
        X_train, X_test, y_train, y_test
    )
    print(random_results.to_string(index=False, float_format=lambda value: f"{value:.4f}"))

    temporal_train, temporal_test, cutoff_year = chronological_split(data)
    temporal_searches = tune_models(
        temporal_train[FEATURES], temporal_train[TARGET]
    )
    selected_name, selected_search = max(
        temporal_searches.items(), key=lambda item: item[1].best_score_
    )
    temporal_predictions = selected_search.predict(temporal_test[FEATURES])
    temporal_metrics = calculate_metrics(temporal_test[TARGET], temporal_predictions)
    temporal_results = pd.DataFrame(
        [
            {
                "Selected_Model": selected_name,
                "Best_Params": str(selected_search.best_params_),
                "Train_Through_Year": cutoff_year,
                "Test_Years": (
                    f"{int(temporal_test['Year'].min())}-"
                    f"{int(temporal_test['Year'].max())}"
                ),
                "Train_Rows": len(temporal_train),
                "Test_Rows": len(temporal_test),
                **temporal_metrics,
            }
        ]
    )

    final_model = selected_search.best_estimator_
    final_model.fit(X, y)
    publisher_summary = summarize_publishers(data)
    scenario_results = publisher_scenario(data, final_model)
    output_dir.mkdir(parents=True, exist_ok=True)
    random_results.to_csv(output_dir / "model_comparison.csv", index=False, encoding="utf-8-sig")
    temporal_results.to_csv(output_dir / "future_year_validation.csv", index=False, encoding="utf-8-sig")
    publisher_summary.to_csv(output_dir / "publisher_summary.csv", index=False, encoding="utf-8-sig")
    scenario_results.to_csv(output_dir / "publisher_scenario.csv", index=False, encoding="utf-8-sig")

    print("\nKIỂM TRA THEO THỜI GIAN (train năm cũ, test năm mới)")
    print(temporal_results.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(
        "\nNHÀ PHÁT HÀNH: trung vị Global_Sales cao nhất "
        f"(chỉ tính publisher có ít nhất {MIN_PUBLISHER_GAMES} game)"
    )
    print(
        publisher_summary.head(10).to_string(
            index=False, float_format=lambda value: f"{value:.3f}"
        )
    )
    print(
        "\nMÔ PHỎNG SO SÁNH PUBLISHER: cùng platform/genre/năm phổ biến nhất "
        "trong cửa sổ 5 năm gần nhất; không phải tác động nhân quả."
    )
    print(scenario_results.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print(
        "\nỨng dụng phù hợp: nhà phát hành và studio có thể dùng kết quả làm "
        "benchmark sơ bộ khi chọn nền tảng/thể loại hoặc lập kế hoạch danh mục. "
        "Bảng publisher mô tả dữ liệu lịch sử, không chứng minh publisher gây ra doanh số."
    )
    print(
        "Hạn chế: dữ liệu chỉ có nền tảng, năm, thể loại, publisher; thiếu ngân sách "
        "marketing, thương hiệu/IP, giá, chất lượng và dữ liệu thị trường hiện tại. "
        "Chỉ số R² thấp hoặc kết quả test kém nghĩa là không nên dùng làm dự báo "
        "doanh thu/phê duyệt đầu tư độc lập."
    )
    print(f"\nĐã lưu 4 báo cáo CSV tại: {output_dir.resolve()}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Áp dụng mô hình tuần 6 để phân tích doanh số và publisher."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path(__file__).resolve().with_name("vgsales.csv"),
        help="Đường dẫn vgsales.csv (mặc định nằm cạnh script).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().with_name("outputs_tuan7"),
        help="Thư mục lưu các bảng kết quả CSV.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(args.data, args.output_dir)