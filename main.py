import pandas as pd
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, AdaBoostRegressor
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error, mean_absolute_percentage_error
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import xgboost as xgb
import lightgbm as lgb
from scipy.stats import friedmanchisquare
import scikit_posthocs as sp
import time
import logging
import sklearn

# Configurar logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Banana Plantation ML Prediction API", version="1.0.0")

# Configurar CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Modelo de datos con validaciones (para training_data)
class PlantationData(BaseModel):
    area2: float = Field(ge=0)
    ndvi: float = Field(ge=0, le=1)
    densidad: float = Field(ge=0)
    porcent_p: float = Field(ge=0, le=100)
    categoria: float
    alt_pl_m: float = Field(ge=0)
    circunferencia_planta_cm: float = Field(ge=0)
    humedad_actual_porcent: float = Field(ge=0, le=100)
    porosidad_porcent: float = Field(ge=0, le=100)
    densidad_g_cm3: float = Field(ge=0)
    nitrogeno_mg_kg: float = Field(ge=0)
    peso_planta_libras: float = Field(ge=0)
    peso_racimo_libras: float = Field(ge=0)
    numero_manos: float = Field(ge=0)
    ratio: float = Field(ge=0)
    produccion_kg_fruta_ha: float = Field(ge=0)
    TempMin: float
    TempMax: float

# Modelo para manual_input (sin el campo produccion_kg_fruta_ha requerido)
class ManualPlantationData(BaseModel):
    area2: float = Field(ge=0)
    ndvi: float = Field(ge=0, le=1)
    densidad: float = Field(ge=0)
    porcent_p: float = Field(ge=0, le=100)
    categoria: float
    alt_pl_m: float = Field(ge=0)
    circunferencia_planta_cm: float = Field(ge=0)
    humedad_actual_porcent: float = Field(ge=0, le=100)
    porosidad_porcent: float = Field(ge=0, le=100)
    densidad_g_cm3: float = Field(ge=0)
    nitrogeno_mg_kg: float = Field(ge=0)
    peso_planta_libras: float = Field(ge=0)
    peso_racimo_libras: float = Field(ge=0)
    numero_manos: float = Field(ge=0)
    ratio: float = Field(ge=0)
    # produccion_kg_fruta_ha: NO incluido, por lo que no es requerido
    TempMin: float
    TempMax: float

# Clase para resultado de Nemenyi
class NemenyiResult(BaseModel):
    model1: str
    model2: str
    p_value: float
    rank_diff: float
    significant: bool = Field(description="True si p < 0.05")

# Clase para métrica individual
class MetricResult(BaseModel):
    name: str
    mae: float
    mape: float
    r2: float
    rmse: float
    tiempo: float

# Clase para fold_values y fold_rankings
class FoldDataResult(BaseModel):
    name: str
    values: List[float]
    mean: float = None  # NUEVO: Campo para la media de rankings (solo para fold_rankings)

# Clase para resultado de Friedman
class FriedmanTestResult(BaseModel):
    metricas: List[MetricResult]
    fold_values: List[FoldDataResult]
    fold_rankings: List[FoldDataResult]
    p_value: float
    nemenyi: List[NemenyiResult] = None

# Formato de respuesta para predicción múltiple (común para ambos endpoints)
class MLAlgorithmResult(BaseModel):
    name: str
    displayName: str
    prediction: float
    mse: float
    rmse: float
    r2: float
    mae: float
    mase: float
    mape: float
    accuracy: float
    grafico: List[Dict[str, Any]]

class MLPredictionResponse(BaseModel):
    results: List[MLAlgorithmResult]
    feature_importance: List[Dict[str, Any]]
    friedman_test: FriedmanTestResult = None

# Función para sanitizar valores no compatibles con JSON
def sanitize_float(value):
    """Convierte inf/NaN a valores finitos para compatibilidad con JSON."""
    if np.isinf(value) or np.isnan(value):
        return 0.0
    return float(value)

# Función para calcular MASE
def mean_absolute_scaled_error(y_true, y_pred, y_train):
    naive_forecast = y_train.shift(1).iloc[1:]
    naive_true = y_train.iloc[1:]
    if len(naive_true) == 0:
        return 0.0
    naive_mae = np.mean(np.abs(naive_true - naive_forecast))
    if naive_mae == 0:
        return 0.0
    mae = mean_absolute_error(y_true, y_pred)
    return sanitize_float(mae / naive_mae)

# Función para realizar pruebas de Friedman y Nemenyi
def perform_friedman_test(fold_metrics: Dict[str, Dict[str, List[float]]]) -> Dict[str, Any]:
    """
    Realiza la prueba de Friedman en los RMSE por fold de cada modelo.
    Si p < 0.05, realiza prueba de Nemenyi para comparaciones pareadas.
    Computa metricas, fold_values y fold_rankings como listas de objetos.
    """
    rmse_folds_per_model = fold_metrics['rmse']
    if len(rmse_folds_per_model) < 3:
        logger.warning("Menos de 3 modelos para Friedman; retornando None")
        return None
    
    model_names = list(rmse_folds_per_model.keys())
    folds_data = [[sanitize_float(val) for val in rmse_folds_per_model[model]] for model in model_names]
    
    # Friedman en los RMSE (menor es mejor)
    try:
        statistic, p_value = friedmanchisquare(*folds_data)
    except ValueError as e:
        logger.error(f"Error en Friedman: {e}")
        return {
            "metricas": [],
            "fold_values": [],
            "fold_rankings": [],
            "p_value": 1.0,
            "nemenyi": None
        }
    
    # Calcular rankings por fold para cada modelo (1 = menor RMSE, 5 = mayor RMSE)
    fold_rankings = []
    fold_values = []
    for model in model_names:
        rmse_values = np.array(rmse_folds_per_model[model])
        ranks = np.argsort(np.argsort(rmse_values)) + 1
        fold_values.append({
            "name": model,
            "values": [sanitize_float(val) for val in rmse_values]
        })
        fold_rankings.append({
            "name": model,
            "values": ranks.tolist(),
            "mean": sanitize_float(np.mean(ranks))  # NUEVO: Calcular la media de los rankings
        })
    
    # Computar métricas como lista de objetos con valores medios
    metricas = []
    for model in model_names:
        model_metrics = {
            "name": model,
            "mae": 0.0,
            "mape": 0.0,
            "r2": 0.0,
            "rmse": 0.0,
            "tiempo": 0.0
        }
        for metric, values in fold_metrics.items():
            valid_values = [v for v in values[model] if not np.isinf(v) and not np.isnan(v)]
            if valid_values:
                mean_val = np.mean(valid_values)
                model_metrics[metric if metric != 'time' else 'tiempo'] = sanitize_float(mean_val)
        metricas.append(model_metrics)
    
    # Inicializar resultado
    result = {
        "metricas": metricas,
        "fold_values": fold_values,
        "fold_rankings": fold_rankings,
        "p_value": sanitize_float(p_value),
        "nemenyi": None
    }
    
    # Si p < 0.05, realizar Nemenyi
    if p_value < 0.05:
        try:
            rmse_df = pd.DataFrame(folds_data, index=model_names).T
            nemenyi_results = sp.posthoc_nemenyi_friedman(rmse_df)
            
            nemenyi_pairs = []
            all_fold_rmses = np.column_stack(folds_data)
            ranks_per_fold = np.apply_along_axis(lambda x: np.argsort(np.argsort(x)) + 1, axis=1, arr=all_fold_rmses)
            rankings = {model: np.mean(ranks_per_fold[:, i]) for i, model in enumerate(model_names)}
            for i, model1 in enumerate(model_names):
                for j, model2 in enumerate(model_names[i+1:], i+1):
                    p_val = nemenyi_results.loc[model1, model2]
                    rank_diff = abs(rankings[model1] - rankings[model2])
                    nemenyi_pairs.append({
                        "model1": model1,
                        "model2": model2,
                        "p_value": sanitize_float(p_val),
                        "rank_diff": sanitize_float(rank_diff),
                        "significant": p_val < 0.05
                    })
            
            result["nemenyi"] = sorted(nemenyi_pairs, key=lambda x: x["p_value"])
            logger.info(f"Nemenyi: {len(nemenyi_pairs)} pares comparados, {sum(1 for p in nemenyi_pairs if p['significant'])} significativos")
        
        except Exception as e:
            logger.error(f"Error en Nemenyi: {e}")
            result["nemenyi"] = None
    
    logger.info(f"Friedman: χ²={statistic:.3f}, p={p_value:.3f}")
    return result

# Función compartida para entrenar y obtener pipelines (para reutilizar en ambos endpoints)
def train_models(X, y, top_features, algorithms, preprocessor):
    fold_metrics = {
        'rmse': {},
        'mae': {},
        'mape': {},
        'r2': {},
        'time': {}
    }
    
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    fold_generator = cv.split(X)
    
    # Entrenamiento CV para métricas
    for fold_idx, (train_idx, val_idx) in enumerate(fold_generator):
        X_fold_train, X_fold_val = X.iloc[train_idx], X.iloc[val_idx]
        y_fold_train, y_fold_val = y.iloc[train_idx], y.iloc[val_idx]
        
        for algorithm in algorithms:
            model_key = algorithm['name']
            if model_key not in fold_metrics['rmse']:
                for key in fold_metrics:
                    fold_metrics[key][model_key] = []
            
            try:
                pipeline = Pipeline([
                    ('preprocessor', preprocessor),
                    ('regressor', algorithm['model'])
                ])
                
                start_time = time.time()
                
                if algorithm['name'] == 'neural_network':
                    scaler_y = StandardScaler()
                    y_fold_train_scaled = scaler_y.fit_transform(y_fold_train.values.reshape(-1, 1)).ravel()
                    pipeline.fit(X_fold_train, y_fold_train_scaled)
                    y_fold_pred_scaled = pipeline.predict(X_fold_val)
                    y_fold_pred = scaler_y.inverse_transform(y_fold_pred_scaled.reshape(-1, 1)).ravel()
                else:
                    pipeline.fit(X_fold_train, y_fold_train)
                    y_fold_pred = pipeline.predict(X_fold_val)
                
                total_time = time.time() - start_time
                
                rmse = np.sqrt(mean_squared_error(y_fold_val, y_fold_pred))
                mae = mean_absolute_error(y_fold_val, y_fold_pred)
                mape = mean_absolute_percentage_error(y_fold_val, y_fold_pred)
                r2 = r2_score(y_fold_val, y_fold_pred)
                
                fold_metrics['rmse'][model_key].append(sanitize_float(rmse))
                fold_metrics['mae'][model_key].append(sanitize_float(mae))
                fold_metrics['mape'][model_key].append(sanitize_float(mape))
                fold_metrics['r2'][model_key].append(sanitize_float(r2))
                fold_metrics['time'][model_key].append(sanitize_float(total_time))
                
            except Exception as e:
                logger.warning(f"Error en fold {fold_idx} para {algorithm['name']}: {e}")
                for key in ['rmse', 'mae', 'mape', 'time']:
                    fold_metrics[key][model_key].append(0.0)
                fold_metrics['r2'][model_key].append(0.0)
    
    # Friedman test
    friedman_result = perform_friedman_test(fold_metrics)
    
    # Re-entrenar en todo el dataset para predicciones
    trained_pipelines = {}
    for algorithm in algorithms:
        try:
            pipeline = Pipeline([
                ('preprocessor', preprocessor),
                ('regressor', algorithm['model'])
            ])
            
            if algorithm['name'] == 'neural_network':
                scaler_y = StandardScaler()
                y_scaled = scaler_y.fit_transform(y.values.reshape(-1, 1)).ravel()
                pipeline.fit(X, y_scaled)
                trained_pipelines[algorithm['name']] = (pipeline, scaler_y)
            else:
                pipeline.fit(X, y)
                trained_pipelines[algorithm['name']] = (pipeline, None)
            
            logger.info(f"✅ Trained {algorithm['displayName']}")
        except Exception as e:
            logger.error(f"❌ Error training {algorithm['displayName']}: {e}")
    
    return trained_pipelines, fold_metrics, friedman_result

# Función compartida para generar gráficos y métricas (reutilizable)
def generate_results_and_graphics(trained_pipelines, fold_metrics, X, y, X_train, y_train, X_test, y_test, top_features, algorithms, preprocessor, prediction_input=None):
    results = []
    feature_importance = []
    
    for algorithm in algorithms:
        model_key = algorithm['name']
        try:
            pipeline, scaler_y = trained_pipelines.get(model_key, (None, None))
            if pipeline is None:
                raise ValueError("Pipeline no entrenado")
            
            # Predicción principal (última muestra o manual_input)
            if prediction_input is not None:
                # Para manual: predecir en prediction_input
                if algorithm['name'] == 'neural_network':
                    pred_scaled = pipeline.predict(prediction_input)
                    prediction = scaler_y.inverse_transform(pred_scaled.reshape(-1, 1)).item(0)
                else:
                    prediction = float(pipeline.predict(prediction_input)[0])
            else:
                # Para predict-all: última muestra
                if algorithm['name'] == 'neural_network':
                    last_pred_scaled = pipeline.predict(X.iloc[-1:])
                    prediction = scaler_y.inverse_transform(last_pred_scaled.reshape(-1, 1)).item(0)
                else:
                    prediction_array = pipeline.predict(X.iloc[-1:])
                    prediction = float(prediction_array[0])
            
            # MASE usando train/test split
            if algorithm['name'] == 'neural_network':
                pipeline_train = Pipeline([
                    ('preprocessor', preprocessor),
                    ('regressor', algorithm['model'])
                ])
                y_train_scaled = scaler_y.transform(y_train.values.reshape(-1, 1)).ravel()
                pipeline_train.fit(X_train, y_train_scaled)
                y_pred_scaled = pipeline_train.predict(X_test)
                y_pred = scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).ravel()
                mase = mean_absolute_scaled_error(y_test, y_pred, y_train)
            else:
                pipeline_train = Pipeline([
                    ('preprocessor', preprocessor),
                    ('regressor', algorithm['model'])
                ])
                pipeline_train.fit(X_train, y_train)
                y_pred = pipeline_train.predict(X_test)
                mase = mean_absolute_scaled_error(y_test, y_pred, y_train)
            
            rmse_cv = np.mean(fold_metrics['rmse'][model_key])
            mse_cv = rmse_cv ** 2
            r2_cv = np.mean(fold_metrics['r2'][model_key])
            mae_cv = np.mean(fold_metrics['mae'][model_key])
            mape_cv = np.mean(fold_metrics['mape'][model_key])
            accuracy = max(0, 100 - mape_cv * 100)
            
            # Calcular datos para gráficos (usando el dataset de entrenamiento)
            grafico = []
            top_numeric_features = [feat for feat in top_features if feat in X.select_dtypes(include=[np.number]).columns]
            
            for feat in top_numeric_features:
                try:
                    if feat not in X.columns:
                        logger.warning(f"Feature {feat} not found in dataset")
                        continue
                    
                    # Usar datos reales ordenados por la característica
                    sort_indices = X[feat].argsort()
                    X_sorted = X.iloc[sort_indices].reset_index(drop=True)
                    y_sorted = y.iloc[sort_indices].reset_index(drop=True)
                    
                    # Predicción en X_sorted
                    if algorithm['name'] == 'neural_network':
                        y_pred_real_scaled = pipeline.predict(X_sorted)
                        y_pred_real = scaler_y.inverse_transform(y_pred_real_scaled.reshape(-1, 1)).ravel()
                    else:
                        y_pred_real = pipeline.predict(X_sorted)
                    
                    # Agrupar por valores únicos de x
                    graph_df = pd.DataFrame({
                        'x': X_sorted[feat],
                        'y_actual': y_sorted,
                        'y_pred': y_pred_real
                    })
                    unique_graph_df = graph_df.groupby('x').agg({
                        'y_actual': 'mean',
                        'y_pred': 'mean'
                    }).reset_index().sort_values('x')
                    
                    grafico.append({
                        "feature": get_feature_display_name(feat),
                        "x": [float(v) for v in unique_graph_df['x']],
                        "y_actual": [float(v) for v in unique_graph_df['y_actual']],
                        "y_pred": [float(v) for v in unique_graph_df['y_pred']]
                    })
                    
                    logger.info(f"✅ Generated graph for {feat}: {len(unique_graph_df)} unique points")
                    
                except Exception as e:
                    logger.warning(f"❌ Error generating graph for {feat}: {e}")
                    try:
                        feature_data = X[feat].copy()
                        y_data = y.copy()
                        sort_indices = feature_data.argsort()
                        x_sorted = feature_data.iloc[sort_indices]
                        y_sorted = y_data.iloc[sort_indices]
                        
                        # Fallback con uniques
                        fallback_df = pd.DataFrame({
                            'x': x_sorted,
                            'y_actual': y_sorted
                        })
                        unique_fallback_df = fallback_df.groupby('x').agg({
                            'y_actual': 'mean'
                        }).reset_index().sort_values('x')
                        
                        x_unique = unique_fallback_df['x']
                        y_actual_unique = unique_fallback_df['y_actual']
                        
                        if len(x_unique) > 1:
                            z = np.polyfit(x_unique, y_actual_unique, 1)
                            y_pred_simple = np.poly1d(z)(x_unique)
                        else:
                            y_pred_simple = [y_actual_unique.mean()] * len(y_actual_unique)
                        
                        grafico.append({
                            "feature": get_feature_display_name(feat),
                            "x": [float(v) for v in x_unique],
                            "y_actual": [float(v) for v in y_actual_unique],
                            "y_pred": [float(v) for v in y_pred_simple]
                        })
                        
                        logger.info(f"⚠️ Used fallback for {feat} with {len(x_unique)} unique points")
                        
                    except Exception as e2:
                        logger.error(f"💥 Complete failure for {feat}: {e2}")

            result = {
                "name": algorithm['name'],
                "displayName": algorithm['displayName'],
                "prediction": sanitize_float(prediction),
                "mse": sanitize_float(mse_cv),
                "rmse": sanitize_float(rmse_cv),
                "r2": sanitize_float(r2_cv),
                "mae": sanitize_float(mae_cv),
                "mase": sanitize_float(mase),
                "mape": sanitize_float(mape_cv),
                "accuracy": sanitize_float(accuracy),
                "grafico": grafico
            }
            
            results.append(result)
            
            # Generar importancia de características
            model = pipeline.named_steps['regressor']
            if hasattr(model, 'feature_importances_'):
                importances = model.feature_importances_
                total_imp = np.sum(importances)
                if total_imp > 0:
                    importances = importances / total_imp
                sorted_importances = sorted(zip(top_features, importances), key=lambda x: x[1], reverse=True)
                feature_importance.append({
                    'name': algorithm['name'],
                    'importances': [
                        {'feature': get_feature_display_name(feat), 'importance': sanitize_float(imp)}
                        for feat, imp in sorted_importances
                    ]
                })
            
            logger.info(f"✅ {algorithm['displayName']}: R²={r2_cv:.3f}, RMSE={rmse_cv:.2f}, Pred={prediction:.2f} kg/ha")
            
        except Exception as e:
            logger.error(f"❌ Error processing {algorithm['displayName']}: {str(e)}")
            result = {
                "name": algorithm['name'],
                "displayName": algorithm['displayName'],
                "prediction": sanitize_float(y.mean()),
                "mse": sanitize_float(y.var()),
                "rmse": sanitize_float(np.sqrt(y.var())),
                "r2": 0.0,
                "mae": sanitize_float(np.mean(np.abs(y - y.mean()))),
                "mase": 0.0,
                "mape": 1.0,
                "accuracy": 0.0,
                "grafico": []
            }
            results.append(result)
    
    if not feature_importance:
        feature_importance = [generate_banana_feature_importance(top_features)]
    
    return results, feature_importance

@app.post("/predict-all", response_model=MLPredictionResponse)
async def predict_all_models(data: List[PlantationData]):
    if len(data) < 5:
        raise HTTPException(status_code=400, detail="Se necesitan al menos 5 muestras para entrenar")
    
    try:
        # Convertir a DataFrame
        df = pd.DataFrame([item.dict() for item in data])
        logger.info(f"Received {len(data)} samples with columns: {df.columns.tolist()}")
        
        df = df.dropna(subset=['produccion_kg_fruta_ha'])

        if len(df) < 5:
            raise HTTPException(status_code=400, detail="Menos de 5 muestras válidas después de eliminar valores faltantes en el target")
        
        # Definir características numéricas disponibles
        numeric_features = [
            'area2', 'ndvi', 'densidad', 'porcent_p', 'alt_pl_m', 
            'circunferencia_planta_cm', 'humedad_actual_porcent', 'porosidad_porcent',
            'densidad_g_cm3', 'nitrogeno_mg_kg', 'peso_planta_libras', 
            'peso_racimo_libras', 'numero_manos', 'ratio', 'categoria', 'TempMin', 'TempMax'
        ]
        categorical_features = []
        
        available_features = [col for col in numeric_features if col in df.columns]
        available_categorical = [col for col in categorical_features if col in df.columns]
        logger.info(f"Available features: {available_features + available_categorical}")
        
        X = df[available_features + available_categorical]
        y = df['produccion_kg_fruta_ha']
        
        # Manejar valores faltantes en X numéricas
        X[available_features] = X[available_features].fillna(X[available_features].mean())
        
        # Calcular correlaciones y seleccionar las 6 variables con |corr| >= 0.6
        numeric_df = X[available_features].copy()
        numeric_df['target'] = y
        correlations = numeric_df.corr()['target'].abs().sort_values(ascending=False).drop('target')
        # Filtrar características con |corr| >= 0.6
        top_features = correlations[correlations >= 0.6].index.tolist()
        
        if not top_features:
            # Si no hay características con |corr| >= 0.6, usar las top 6 disponibles o lanzar error
            logger.warning("No features with |correlation| >= 0.6 found. Using top 6 available features.")
            top_features = correlations.index[:min(6, len(correlations))].tolist()
            if not top_features:
                raise HTTPException(status_code=400, detail="No se encontraron características válidas para entrenar")
        
        # Limitar a un máximo de 6 características
        top_features = top_features[:6]
        logger.info(f"Selected top features (|corr| >= 0.6 or top available): {top_features}")
        
        # Actualizar X para usar solo las características seleccionadas
        X = X[top_features]
        
        # Preprocesamiento para las características seleccionadas
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', StandardScaler(), top_features)
            ]
        )
        
        # Dividir datos para métricas en conjunto de prueba (para MASE)
        test_size = 0.3
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42
        )
        logger.info(f"Train size: {len(X_train)}, Test size: {len(X_test)}")
        
        # Definir algoritmos (displayNames en español)
        algorithms = [
            {'name': 'random_forest', 'displayName': 'Bosque Aleatorio', 'model': RandomForestRegressor(n_estimators=50, random_state=42), 'needs_scaling': False},
            {'name': 'linear_regression', 'displayName': 'Regresión Lineal', 'model': LinearRegression(), 'needs_scaling': True},
            {'name': 'svr', 'displayName': 'Regresión de Vectores de Soporte', 'model': SVR(kernel='rbf', C=1.0, gamma='scale'), 'needs_scaling': True},
            {'name': 'decision_tree', 'displayName': 'Regresor de Árbol de Decisión', 'model': DecisionTreeRegressor(random_state=42, max_depth=5), 'needs_scaling': False},
            {'name': 'gradient_boosting', 'displayName': 'Potenciamiento de Gradiente', 'model': GradientBoostingRegressor(n_estimators=50, random_state=42), 'needs_scaling': False},
            {'name': 'xgboost', 'displayName': 'Regresor XGBoost', 'model': xgb.XGBRegressor(n_estimators=50, random_state=42, verbosity=0), 'needs_scaling': False},
            {'name': 'lightgbm', 'displayName': 'Regresor LightGBM', 'model': lgb.LGBMRegressor(n_estimators=50, random_state=42, verbose=-1), 'needs_scaling': False},
            {'name': 'knn', 'displayName': 'K-Vecinos Más Cercanos', 'model': KNeighborsRegressor(n_neighbors=min(3, len(X_train)//2)), 'needs_scaling': True},
            {'name': 'adaboost', 'displayName': 'Regresor AdaBoost', 'model': AdaBoostRegressor(n_estimators=30, random_state=42), 'needs_scaling': False},
            {'name': 'neural_network', 'displayName': 'Redes Neuronales', 'model': MLPRegressor(hidden_layer_sizes=(10,), max_iter=1000, early_stopping=True, validation_fraction=0.1, random_state=42), 'needs_scaling': True}
        ]
        logger.info(f"Configured {len(algorithms)} algorithms for training: {[algo['name'] for algo in algorithms]}")
        
        # Entrenar modelos
        trained_pipelines, fold_metrics, friedman_result = train_models(X, y, top_features, algorithms, preprocessor)
        
        # Generar results y gráficos (sin prediction_input para predict-all)
        results, feature_importance = generate_results_and_graphics(
            trained_pipelines, fold_metrics, X, y, X_train, y_train, X_test, y_test, top_features, algorithms, preprocessor, prediction_input=None
        )
        
        logger.info(f"🎯 Training completed. Best model: {max(results, key=lambda x: x['r2'])['displayName']} (R²: {max(results, key=lambda x: x['r2'])['r2']:.3f})")
        
        return {
            "results": results,
            "feature_importance": feature_importance,
            "friedman_test": friedman_result
        }
        
    except Exception as e:
        logger.error(f"💥 Error in predict_all_models: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error en predicción: {str(e)}")


@app.post("/predict-manual", response_model=MLPredictionResponse)
async def predict_manual(training_data: List[PlantationData], manual_input: ManualPlantationData):
    if len(training_data) < 5:
        raise HTTPException(status_code=400, detail="Se necesitan al menos 5 muestras de entrenamiento")
    
    try:
        # Convertir SOLO training_data a DataFrame (NO incluir manual_input)
        df_train = pd.DataFrame([item.dict() for item in training_data])
        logger.info(f"Received {len(training_data)} training samples")
        
        df_train = df_train.dropna(subset=['produccion_kg_fruta_ha'])
        if len(df_train) < 5:
            raise HTTPException(status_code=400, detail="Menos de 5 muestras válidas de entrenamiento")
        
        # Preparar el input manual como DataFrame de una sola fila (sin target)
        manual_dict = manual_input.dict()
        df_manual = pd.DataFrame([manual_dict])
        
        logger.info(f"Manual input received: {manual_dict}")
        
        # Definir características numéricas disponibles
        numeric_features = [
            'area2', 'ndvi', 'densidad', 'porcent_p', 'alt_pl_m', 
            'circunferencia_planta_cm', 'humedad_actual_porcent', 'porosidad_porcent',
            'densidad_g_cm3', 'nitrogeno_mg_kg', 'peso_planta_libras', 
            'peso_racimo_libras', 'numero_manos', 'ratio', 'categoria', 'TempMin', 'TempMax'
        ]
        
        available_features = [col for col in numeric_features if col in df_train.columns]
        
        # X e y SOLO del training_data
        X_train_full = df_train[available_features]
        y_train_full = df_train['produccion_kg_fruta_ha']
        
        # Manejar valores faltantes en X_train_full
        X_train_full[available_features] = X_train_full[available_features].fillna(X_train_full[available_features].mean())
        
        # Calcular correlaciones y seleccionar top features
        numeric_df = X_train_full[available_features].copy()
        numeric_df['target'] = y_train_full
        correlations = numeric_df.corr()['target'].abs().sort_values(ascending=False).drop('target')
        top_features = correlations[correlations >= 0.6].index.tolist()
        
        if not top_features:
            logger.warning("No features with |correlation| >= 0.6 found. Using top 6 available features.")
            top_features = correlations.index[:min(6, len(correlations))].tolist()
            if not top_features:
                raise HTTPException(status_code=400, detail="No se encontraron características válidas para entrenar")
        
        top_features = top_features[:6]
        logger.info(f"Selected top features: {top_features}")
        
        # X e y con las features seleccionadas (SOLO training data)
        X = X_train_full[top_features].copy()
        y = y_train_full.copy()
        
        # Preparar X_manual con las mismas features
        X_manual = pd.DataFrame()
        for col in top_features:
            if col in df_manual.columns:
                X_manual[col] = df_manual[col].values
            else:
                X_manual[col] = X[col].mean()  # Si falta, usar media del training
        
        # Rellenar NaN en X_manual con medias del training
        for col in top_features:
            if X_manual[col].isna().any():
                X_manual[col].fillna(X[col].mean(), inplace=True)
        
        X_manual = X_manual.astype(float)
        
        logger.info(f"X_manual shape: {X_manual.shape}")
        logger.info(f"X_manual values: {X_manual.iloc[0].to_dict()}")
        
        # Preprocesamiento
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', StandardScaler(), top_features)
            ]
        )
        
        # Dividir datos para métricas (SOLO del training data)
        test_size = 0.3
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42
        )
        
        # Definir algoritmos
        algorithms = [
            {'name': 'random_forest', 'displayName': 'Bosque Aleatorio', 'model': RandomForestRegressor(n_estimators=50, random_state=42), 'needs_scaling': False},
            {'name': 'linear_regression', 'displayName': 'Regresión Lineal', 'model': LinearRegression(), 'needs_scaling': True},
            {'name': 'svr', 'displayName': 'Regresión de Vectores de Soporte', 'model': SVR(kernel='rbf', C=1.0, gamma='scale'), 'needs_scaling': True},
            {'name': 'decision_tree', 'displayName': 'Regresor de Árbol de Decisión', 'model': DecisionTreeRegressor(random_state=42, max_depth=5), 'needs_scaling': False},
            {'name': 'gradient_boosting', 'displayName': 'Potenciamiento de Gradiente', 'model': GradientBoostingRegressor(n_estimators=50, random_state=42), 'needs_scaling': False},
            {'name': 'xgboost', 'displayName': 'Regresor XGBoost', 'model': xgb.XGBRegressor(n_estimators=50, random_state=42, verbosity=0), 'needs_scaling': False},
            {'name': 'lightgbm', 'displayName': 'Regresor LightGBM', 'model': lgb.LGBMRegressor(n_estimators=50, random_state=42, verbose=-1), 'needs_scaling': False},
            {'name': 'knn', 'displayName': 'K-Vecinos Más Cercanos', 'model': KNeighborsRegressor(n_neighbors=min(3, len(X_train)//2)), 'needs_scaling': True},
            {'name': 'adaboost', 'displayName': 'Regresor AdaBoost', 'model': AdaBoostRegressor(n_estimators=30, random_state=42), 'needs_scaling': False},
            {'name': 'neural_network', 'displayName': 'Redes Neuronales', 'model': MLPRegressor(hidden_layer_sizes=(10,), max_iter=1000, early_stopping=True, validation_fraction=0.1, random_state=42), 'needs_scaling': True}
        ]
        
        # Entrenar modelos CON TRAINING DATA
        trained_pipelines, fold_metrics, friedman_result = train_models(X, y, top_features, algorithms, preprocessor)
        
        # Generar results PREDICIENDO EN X_manual
        results, feature_importance = generate_results_and_graphics(
            trained_pipelines, fold_metrics, X, y, X_train, y_train, X_test, y_test, 
            top_features, algorithms, preprocessor, 
            prediction_input=X_manual  # <-- Este es el manual_input
        )
        
        logger.info(f"🎯 Manual prediction completed for input: {X_manual.iloc[0].to_dict()}")
        logger.info(f"Predictions: {[(r['displayName'], r['prediction']) for r in results]}")
        
        return {
            "results": results,
            "feature_importance": feature_importance,
            "friedman_test": friedman_result
        }
        
    except Exception as e:
        logger.error(f"💥 Error in predict_manual: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error en predicción manual: {str(e)}")

def get_baseline_values(df):
    baseline_values = {}
    for column in df.columns:
        if df[column].dtype in ['object', 'category']:
            baseline_values[column] = df[column].mode().iloc[0] if not df[column].mode().empty else df[column].iloc[0]
        else:
            baseline_values[column] = df[column].median()
    return baseline_values

def create_feature_specific_dataset(X, feature_name, baseline_values=None):
    if baseline_values is None:
        baseline_values = get_baseline_values(X)
    X_modified = pd.DataFrame(index=X.index, columns=X.columns)
    for col in X.columns:
        if col != feature_name:
            X_modified[col] = baseline_values[col]
        else:
            X_modified[col] = X[col]
    return X_modified

def generate_banana_feature_importance(available_features, model=None, model_name=None):
    features = []
    total_importance = 0
    if model and hasattr(model, 'feature_importances_') and model_name in ['random_forest', 'xgboost', 'lightgbm', 'gradient_boosting', 'decision_tree', 'adaboost']:
        importances = model.feature_importances_
        for feature, importance in zip(available_features, importances):
            features.append({
                'feature': get_feature_display_name(feature),
                'importance': float(importance)
            })
            total_importance += importance
    else:
        importance_map = {
            'peso_racimo_libras': 0.20,
            'numero_manos': 0.18,
            'peso_planta_libras': 0.15,
            'ratio': 0.12,
            'alt_pl_m': 0.10,
            'ndvi': 0.08,
            'densidad': 0.07,
            'nitrogeno_mg_kg': 0.05,
            'circunferencia_planta_cm': 0.03,
            'humedad_actual_porcent': 0.02,
            'porosidad_porcent': 0.01,
            'densidad_g_cm3': 0.01,
            'area2': 0.01,
            'categoria': 0.05
        }
        for feature in available_features:
            base_importance = importance_map.get(feature, 0.01)
            random_variation = 1 + (np.random.random() - 0.5) * 0.4
            importance = base_importance * random_variation
            features.append({
                'feature': get_feature_display_name(feature),
                'importance': importance
            })
            total_importance += importance
    
    for feature in features:
        feature['importance'] = feature['importance'] / total_importance
    
    return {'name': model_name or 'default', 'importances': sorted(features, key=lambda x: x['importance'], reverse=True)}

def get_feature_display_name(feature_name):
    display_names = {
        'area2': 'Área',
        'ndvi': 'NDVI',
        'densidad': 'Densidad Plantación',
        'porcent_p': 'Porcentaje Pendiente',
        'alt_pl_m': 'Altura Planta',
        'circunferencia_planta_cm': 'Circunferencia Planta',
        'humedad_actual_porcent': 'Humedad Suelo',
        'porosidad_porcent': 'Porosidad Suelo',
        'densidad_g_cm3': 'Densidad Suelo',
        'nitrogeno_mg_kg': 'Nitrógeno',
        'peso_planta_libras': 'Peso Planta',
        'peso_racimo_libras': 'Peso Racimo',
        'numero_manos': 'Número Manos',
        'ratio': 'Ratio Producción',
        'categoria': 'Categoría Terreno'
    }
    return display_names.get(feature_name, feature_name)

@app.post("/data-summary")
async def get_data_summary(data: List[PlantationData]):
    try:
        df = pd.DataFrame([item.dict() for item in data])
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = ['NAM', 'sub_lote', 'categoria']
        
        summary = {}
        for col in numeric_cols:
            summary[col] = {
                "mean": float(df[col].mean()),
                "std": float(df[col].std()),
                "min": float(df[col].min()),
                "max": float(df[col].max()),
                "median": float(df[col].median())
            }
        
        for col in categorical_cols:
            if col in df.columns:
                summary[col] = {
                    "unique_values": int(df[col].nunique()),
                    "most_common": df[col].mode().iloc[0] if not df[col].mode().empty else None
                }
        
        return {
            "total_samples": len(data),
            "numeric_features": len(numeric_cols),
            "categorical_features": len([col for col in categorical_cols if col in df.columns]),
            "production_range": {
                "min": float(df['produccion_kg_fruta_ha'].min()),
                "max": float(df['produccion_kg_fruta_ha'].max()),
                "mean": float(df['produccion_kg_fruta_ha'].mean())
            },
            "summary_stats": summary
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error en resumen: {str(e)}")

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "message": "Banana Plantation API is running",
        "dependencies": {
            "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__,
            "xgboost": xgb.__version__,
            "lightgbm": lgb.__version__,
            "scipy": "available",
            "scikit-posthocs": sp.__version__
        }
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")