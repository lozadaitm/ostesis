import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from scipy.optimize import minimize

# Cargar datos de entrada (sin float_precision porque no es válido en read_excel)
df = pd.read_excel("Fase1_output.xlsx")
df["TRIMESTRE"] = pd.PeriodIndex(df["TRIMESTRE"], freq="Q")

# Inicializar columnas simuladas
cols_out = [
    "w_micro_sim", "w_otras_sim", "w_resto_sim",
    "Pred_NPL_Micro", "Pred_Rate_Otras",
    "ROA_Sim", "Volumen_Micro_Vigente_Sim", "Delta_Volumen"
]
for col in cols_out:
    df[col] = np.nan

# Calcular volumen vigente real
df["Volumen_Micro_Vigente_Real"] = (
    df["CBT_R"] * df["PartMicro_pct"] / 100 * (1 - df["NPLMicro_pct"] / 100)
)

features = [
    'Infl_pct_t_1', 'TCO_t_1', 'M2_R_t_1', 'PIB_R_t_1', 'Encaje_pct_t_1',
    'TasaAct_pct_t_1', 'Activos_R_t_1', 'Captaciones_R_t_1',
    'CBT_R_t_1', 'ROA_pct_t_1'
]

# Loop por banco
for banco in df["Banco"].unique():
    df_banco = df[df["Banco"] == banco].copy().sort_values("TRIMESTRE").reset_index()
    train_data = df_banco[features + ["NPLMicro_pct", "Rate_Otras"]].dropna()

    if train_data.shape[0] >= 3:
        model_npl = RandomForestRegressor(
            n_estimators=100, max_depth=6, min_samples_leaf=2,
            max_features="sqrt", bootstrap=True, random_state=42
        )
        model_otras = RandomForestRegressor(
            n_estimators=100, max_depth=6, min_samples_leaf=2,
            max_features="sqrt", bootstrap=True, random_state=42
        )
        model_npl.fit(train_data[features], train_data["NPLMicro_pct"])
        model_otras.fit(train_data[features], train_data["Rate_Otras"])
        modelos_ok = True
    else:
        modelos_ok = False

    for i in range(len(df_banco)):
        idx = df_banco.loc[i, "index"]
        row = df_banco.loc[i]

        def copiar_valores_reales():
            df.loc[idx, "w_micro_sim"] = row["PartMicro_pct"]
            df.loc[idx, "w_otras_sim"] = row["PartOtras_Calc"]
            df.loc[idx, "w_resto_sim"] = 100 - row["PartMicro_pct"] - row["PartOtras_Calc"]
            df.loc[idx, "Volumen_Micro_Vigente_Sim"] = df.loc[idx, "Volumen_Micro_Vigente_Real"]
            df.loc[idx, "ROA_Sim"] = row["ROA_pct"]
            df.loc[idx, "Delta_Volumen"] = 0

        if i < 1 or not modelos_ok:
            copiar_valores_reales()
            continue

        x_test = row[features]
        if x_test.isna().any():
            copiar_valores_reales()
            continue

        # Predicción de tasas
        pred_npl_micro = model_npl.predict(x_test.values.reshape(1, -1))[0]
        pred_rate_otras = model_otras.predict(x_test.values.reshape(1, -1))[0]
        df.loc[idx, "Pred_NPL_Micro"] = pred_npl_micro
        df.loc[idx, "Pred_Rate_Otras"] = pred_rate_otras

        # Parámetros
        cbt = row["CBT_R"]
        npl_proxy = row["NPL_Proxy"]
        roa_real = row["ROA_pct"]
        activos = row["Activos_R"]
        eff = row["Eff_Ratio_Proxy"]
        tasa_real = (1 + row["TasaAct_pct"]/100) / (1 + row["Infl_pct"]/100) - 1

        piso_micro = row["GavetaMicro_pct"]
        piso_otras = row["GavetaOtras_pct"]

        ref_micro = df.loc[df_banco.loc[i-1, "index"], "w_micro_sim"]
        ref_otras = df.loc[df_banco.loc[i-1, "index"], "w_otras_sim"]

        def objetivo(x):
            wm, wo = x
            wr = 100 - wm - wo
            return -cbt * (
                wm*(1 - pred_npl_micro/100) +
                wo*(1 - pred_rate_otras/100) +
                wr*(1 - npl_proxy/100)
            ) / 100

        def restric_presupuesto(x): return 100.0 - x[0] - x[1]
        def restric_piso_micro(x): return x[0] - piso_micro
        def restric_piso_otras(x): return x[1] - piso_otras
        def restric_riesgo(x):
            wm, wo = x
            wr = 100 - wm - wo
            npl_sim = wm * pred_npl_micro/100 + wo * pred_rate_otras/100 + wr * npl_proxy/100
            return row["NPL_Total_Real"] - npl_sim
        def restric_roa(x):
            wm, wo = x
            wr = 100 - wm - wo
            vigente_sim = cbt * (
                wm*(1 - pred_npl_micro/100) +
                wo*(1 - pred_rate_otras/100) +
                wr*(1 - npl_proxy/100)
            ) / 100
            vigente_real = df.loc[idx, "Volumen_Micro_Vigente_Real"]
            delta_ing = (vigente_sim - vigente_real) * tasa_real
            delta_util = delta_ing * (1 - eff)
            roa_sim = roa_real + delta_util / activos
            return roa_sim - (roa_real - 0.05)

        def restric_suav_micro_sup(x): return x[0] - (ref_micro - 15)
        def restric_suav_micro_inf(x): return (ref_micro + 15) - x[0]
        def restric_suav_otras_sup(x): return x[1] - (ref_otras - 15)
        def restric_suav_otras_inf(x): return (ref_otras + 15) - x[1]

        restricciones = [
            {"type": "ineq", "fun": restric_presupuesto},
            {"type": "ineq", "fun": restric_piso_micro},
            {"type": "ineq", "fun": restric_piso_otras},
            {"type": "ineq", "fun": restric_riesgo},
            {"type": "ineq", "fun": restric_roa},
            {"type": "ineq", "fun": restric_suav_micro_sup},
            {"type": "ineq", "fun": restric_suav_micro_inf},
            {"type": "ineq", "fun": restric_suav_otras_sup},
            {"type": "ineq", "fun": restric_suav_otras_inf}
        ]

        resultado = minimize(
            objetivo,
            x0=[row["PartMicro_pct"], row["PartOtras_Calc"]],
            bounds=[(0, 100), (0, 100)],
            constraints=restricciones,
            method="SLSQP",
            options={"maxiter": 200}
        )

        if not resultado.success:
            copiar_valores_reales()
            continue

        wm, wo = resultado.x
        wr = 100 - wm - wo
        vol_sim = cbt * wm/100 * (1 - pred_npl_micro/100)

        df.loc[idx, "w_micro_sim"] = wm
        df.loc[idx, "w_otras_sim"] = wo
        df.loc[idx, "w_resto_sim"] = wr
        df.loc[idx, "Volumen_Micro_Vigente_Sim"] = vol_sim
        df.loc[idx, "Delta_Volumen"] = vol_sim - df.loc[idx, "Volumen_Micro_Vigente_Real"]
        df.loc[idx, "ROA_Sim"] = roa_real + (
            (vol_sim - df.loc[idx, "Volumen_Micro_Vigente_Real"]) * tasa_real * (1 - eff)
        ) / activos

# Exportar resultados con 15 decimales de precisión
df.to_excel("Fase2_output_CorreccionDecimales.xlsx", index=False, float_format="%.15f")
print("Fase 2 completada con precisión extendida (15 decimales).")
