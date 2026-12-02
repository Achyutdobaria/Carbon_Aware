import numpy as np
import pandas as pd

def load_neso_data(filepath):
    print(f"Loading real NESO data from {filepath}...")
    df = pd.read_csv(filepath)
    df['datetime_start'] = pd.to_datetime(df['datetime_start']).dt.tz_localize(None)
    df.set_index('datetime_start', inplace=True)
    df.sort_index(inplace=True)
    return df

def run_simulation(df, noise_levels=[0, 20, 50], seeds=30):
    results = []
    days = np.unique(df.index.date)[1:]
    for noise in noise_levels:
        for seed in range(seeds):
            np.random.seed(seed)
            for current_date in days:
                start_time = pd.Timestamp(current_date) + pd.Timedelta(hours=18)
                end_time = pd.Timestamp(current_date) + pd.Timedelta(hours=23, minutes=30)
                actual_window = df.loc[start_time:end_time]
                if len(actual_window) != 12:
                    continue
                prev_start = start_time - pd.Timedelta(days=1)
                prev_end = end_time - pd.Timedelta(days=1)
                forecast_window = df.loc[prev_start:prev_end].copy()
                if len(forecast_window) != 12:
                    continue
                if noise > 0:
                    added_noise = np.random.normal(0, noise, len(forecast_window))
                    forecast_window['forecast_intensity'] = np.clip(forecast_window['actual_intensity'] + added_noise, 0, None)
                else:
                    forecast_window['forecast_intensity'] = forecast_window['actual_intensity'].values
                forecast_vals = forecast_window['forecast_intensity'].values
                actual_vals = actual_window['actual_intensity'].values
                forecast_1hr_avgs = [ (forecast_vals[i] + forecast_vals[i+1])/2 for i in range(11) ]
                start_imm_idx = 0
                cleanest_idx = np.argmin(forecast_1hr_avgs)
                baseline_forecast = forecast_1hr_avgs[0]
                best_forecast = forecast_1hr_avgs[cleanest_idx]
                if best_forecast <= baseline_forecast * 0.85:
                    threshold_idx = cleanest_idx
                else:
                    threshold_idx = start_imm_idx
                def score_policy(idx):
                    emissions = (actual_vals[idx] * 0.5) + (actual_vals[idx+1] * 0.5)
                    delay_mins = idx * 30
                    return emissions, delay_mins
                imm_emis, imm_delay = score_policy(start_imm_idx)
                clean_emis, clean_delay = score_policy(cleanest_idx)
                thresh_emis, thresh_delay = score_policy(threshold_idx)
                results.append({
                    'date': current_date,
                    'noise_level': noise,
                    'seed': seed,
                    'imm_emissions': imm_emis,
                    'imm_delay': imm_delay,
                    'clean_emissions': clean_emis,
                    'clean_delay': clean_delay,
                    'thresh_emissions': thresh_emis,
                    'thresh_delay': thresh_delay
                })
    return pd.DataFrame(results)

def summarize_results(results_df):
    summary = []
    daily_avg = results_df.groupby(['noise_level', 'date']).mean(numeric_only=True).reset_index()
    for noise in [0, 20, 50]:
        noise_data = daily_avg[daily_avg['noise_level'] == noise]
        clean_error_rate = (results_df[(results_df['noise_level'] == noise) &
                                       (results_df['clean_delay'] > 0) &
                                       (results_df['clean_emissions'] > results_df['imm_emissions'])].shape[0] /
                            max(1, results_df[(results_df['noise_level'] == noise) & (results_df['clean_delay'] > 0)].shape[0])) * 100
        thresh_error_rate = (results_df[(results_df['noise_level'] == noise) &
                                        (results_df['thresh_delay'] > 0) &
                                        (results_df['thresh_emissions'] > results_df['imm_emissions'])].shape[0] /
                             max(1, results_df[(results_df['noise_level'] == noise) & (results_df['thresh_delay'] > 0)].shape[0])) * 100
        summary.append({
            'Noise (gCO2/kWh)': noise,
            'Policy': 'Immediate',
            'Mean CO2 (g)': round(noise_data['imm_emissions'].mean(), 1) if not noise_data.empty else 0,
            'Mean Delay (min)': 0,
            'Error Rate (%)': 'N/A'
        })
        summary.append({
            'Noise (gCO2/kWh)': noise,
            'Policy': 'Cleanest Window',
            'Mean CO2 (g)': round(noise_data['clean_emissions'].mean(), 1) if not noise_data.empty else 0,
            'Mean Delay (min)': round(noise_data['clean_delay'].mean(), 1) if not noise_data.empty else 0,
            'Error Rate (%)': round(clean_error_rate, 1)
        })
        summary.append({
            'Noise (gCO2/kWh)': noise,
            'Policy': '15% Threshold',
            'Mean CO2 (g)': round(noise_data['thresh_emissions'].mean(), 1) if not noise_data.empty else 0,
            'Mean Delay (min)': round(noise_data['thresh_delay'].mean(), 1) if not noise_data.empty else 0,
            'Error Rate (%)': round(thresh_error_rate, 1)
        })
    return pd.DataFrame(summary)

if __name__ == "__main__":
    df = load_neso_data('neso_raw_data_jan_mar_2025.csv')
    results_df = run_simulation(df)
    summary_df = summarize_results(results_df)
    print(summary_df.to_string(index=False))
