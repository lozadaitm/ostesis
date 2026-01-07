import pandas as pd
import numpy as np

# Cargar archivo Excel
archivo = "Datos Cuantitativos.xlsx"
macro_df = pd.read_excel(archivo, sheet_name="MACROREGULATORIAS")

# Convertir INPC a texto para preservar su precisión exacta
macro_df["INPC"] = macro_df["INPC"].apply(lambda x: f"{int(x)}")

# Bancos a procesar
bancos = ['BANESCO', 'MERCANTIL', 'PROVINCIAL', 'EXTERIOR', 'BANCARIBE', 'BNC']
bancos_dfs = []

# Cargar y etiquetar data por banco
for banco in bancos:
    df_banco = pd.read_excel(archivo, sheet_name=banco)
    df_banco["Banco"] = banco
    df_banco = df_banco.merge(macro_df, on="TRIMESTRE", how="left")
    bancos_dfs.append(df_banco)

# Consolidar en un solo DataFrame
df = pd.concat(bancos_dfs, ignore_index=True)

# Convertir TRIMESTRE a formato datetime compatible
df["TRIMESTRE"] = df["TRIMESTRE"].str.replace("q", "Q")
df["TRIMESTRE"] = pd.PeriodIndex(df["TRIMESTRE"], freq="Q")
df = df.sort_values(["Banco", "TRIMESTRE"]).reset_index(drop=True)

# Generar variables t-1
cols_lag = ['PIB_R', 'Infl_pct', 'Encaje_pct', 'M2_R', 'TCO', 'TasaAct_pct',
            'Activos_R', 'Captaciones_R', 'CBT_R', 'ROA_pct']
for col in cols_lag:
    df[f"{col}_t_1"] = df.groupby("Banco")[col].shift(1)

# Imputar NaNs de gavetas con 0
gaveta_cols = [c for c in df.columns if c.startswith("Gaveta")]
df[gaveta_cols] = df[gaveta_cols].fillna(0)

# Cálculo PartOtras_Calc
componentes_otras = ["PartAgric_pct", "PartManuf_pct", "PartTuris_pct", "PartHipo_pct"]
df["PartOtras_Calc"] = df[componentes_otras].sum(axis=1)

# Calcular tasa intrínseca de mora Rate_Otras
df["Rate_Otras"] = np.where(
    df["PartOtras_Calc"] > 0.01,
    df["NPLOtras_pct"] / df["PartOtras_Calc"],
    0
)
df["Rate_Otras"] = df["Rate_Otras"].replace(0, 0.01)

# Calcular Eff_Ratio_Proxy
CBT = df["CBT_R"]
TasaAct = df["TasaAct_pct"] / 100
Activos = df["Activos_R"]
ROA = df["ROA_pct"] / 100
Ing_Est = CBT * TasaAct
Util_Est = Activos * ROA
df["Ratio_Calc"] = 1 - (Util_Est / Ing_Est)

Eff_Proxy = np.where(
    (df["Infl_pct"] > 100) | (df["Ratio_Calc"] < 0.10) | (df["Ratio_Calc"] > 0.95) | (~np.isfinite(df["Ratio_Calc"])),
    0.60,
    df["Ratio_Calc"]
)
df["Eff_Ratio_Proxy"] = pd.Series(Eff_Proxy).clip(0.10, 1.50).fillna(0.60)

# Imputar NPL_Proxy (riesgo no observado del resto)
df["NPL_Proxy"] = df["Rate_Otras"]

# Calcular NPL_Total_Real
df["w_micro"] = df["PartMicro_pct"]
df["w_otras"] = df["PartOtras_Calc"]
df["w_resto"] = 100.0 - (df["w_micro"] + df["w_otras"])

df["NPL_Total_Real"] = (
    df["w_micro"] * df["NPLMicro_pct"] +
    df["w_otras"] * df["Rate_Otras"] +
    df["w_resto"] * df["NPL_Proxy"]
)

# Eliminar columnas auxiliares de pesos
df.drop(columns=["w_micro", "w_otras", "w_resto"], inplace=True)

# Exportar como CSV con alta precisión
df.to_csv("Fase1_output.csv", index=False, float_format="%.15f")

print("Fase 1 completada. Archivo exportado como 'Fase1_output.csv' sin redondeos.")
