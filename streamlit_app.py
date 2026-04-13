import csv
import numbers
import streamlit as st
import pandas as pd

st.set_page_config(
    page_title='Sensor dashboard',
    page_icon=':satellite:',
)

# -----------------------------------------------------------------------------
# Data helpers.

@st.cache_data
def load_sensor_data(uploaded_file):
    uploaded_file.seek(0)
    sample = uploaded_file.read(8192)
    if isinstance(sample, bytes):
        sample = sample.decode('utf-8', errors='replace')
    uploaded_file.seek(0)

    try:
        df = pd.read_csv(uploaded_file, comment='#')
    except (pd.errors.ParserError, UnicodeDecodeError):
        uploaded_file.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=',;\t|')
            df = pd.read_csv(uploaded_file, sep=dialect.delimiter, comment='#')
            if df.shape[1] > 1:
                return df
        except (csv.Error, pd.errors.ParserError, UnicodeDecodeError):
            pass

        uploaded_file.seek(0)
        for sep in [',', ';', '\t', '|']:
            try:
                df = pd.read_csv(uploaded_file, sep=sep, comment='#')
                if df.shape[1] > 1:
                    return df
            except (pd.errors.ParserError, UnicodeDecodeError):
                pass
            uploaded_file.seek(0)

        uploaded_file.seek(0)
        return pd.read_csv(uploaded_file, sep=None, engine='python', comment='#')
    else:
        if df.shape[1] == 1 and any(delim in sample for delim in [';', '\t', '|']):
            uploaded_file.seek(0)
            for sep in [',', ';', '\t', '|']:
                try:
                    df2 = pd.read_csv(uploaded_file, sep=sep, comment='#')
                    if df2.shape[1] > 1:
                        return df2
                except (pd.errors.ParserError, UnicodeDecodeError):
                    pass
                uploaded_file.seek(0)

        return df


def find_timestamp_column(df):
    candidates = [
        'elapsed_ms', 'elapsed', 'time_ms', 'time_s', 'seconds',
        'timestamp', 'time', 'datetime', 'date', 'ts', 'date_time', 'time_stamp'
    ]

    lower_columns = {c.lower(): c for c in df.columns}
    for name in candidates:
        if name in lower_columns:
            return lower_columns[name]

    best_column = None
    best_valid = 0
    for col in df.columns:
        parsed = pd.to_datetime(df[col], errors='coerce')
        valid = parsed.notna().sum()
        if valid > best_valid:
            best_valid = valid
            best_column = col

    if best_valid >= 0.7 * len(df):
        return best_column

    return None


def is_elapsed_time_column(name, series):
    lower_name = name.lower()
    if any(key in lower_name for key in ['elapsed', 'time_ms', 'elapsed_ms', 'millis', 'ms']):
        return True
    if 'time' in lower_name and pd.api.types.is_numeric_dtype(series):
        return True
    return False


def format_time_value(value):
    if isinstance(value, numbers.Number):
        seconds = float(value)
        minutes = int(seconds // 60)
        remaining = seconds - minutes * 60
        if minutes:
            return f'{minutes}m {remaining:.1f}s'
        return f'{remaining:.1f}s'
    return str(value)


def group_value_columns(columns):
    groups = []
    remaining = set(columns)

    definitions = [
        ('Electrical', ['voltage', 'current', 'power', 'energy']),
        ('Mechanical', ['rpm', 'speed', 'gear']),
        ('Temperature / SOC', ['temp', 'soc', 'state_of_charge', 'battery']),
    ]

    for title, keywords in definitions:
        group = [c for c in columns if any(k in c.lower() for k in keywords)]
        if group:
            groups.append((title, group))
            remaining -= set(group)

    if remaining:
        groups.append(('Other', [c for c in columns if c in remaining]))

    return groups


def group_long_sensors(sensors):
    return group_value_columns(sensors)


def find_sensor_column(df):
    candidates = ['sensor', 'sensor_id', 'device', 'device_id', 'name', 'tag']
    lower_columns = {c.lower(): c for c in df.columns}
    for name in candidates:
        if name in lower_columns:
            return lower_columns[name]
    return None


def normalize_sensor_data(df):
    df = df.copy()
    timestamp_column = find_timestamp_column(df)
    if timestamp_column is None:
        raise ValueError('Could not find a timestamp column. Ensure your CSV has a date/time column.')

    if is_elapsed_time_column(timestamp_column, df[timestamp_column]):
        df['timestamp'] = pd.to_numeric(df[timestamp_column], errors='coerce')
        if df['timestamp'].isna().all():
            raise ValueError('Could not parse elapsed time values in the timestamp column.')

        # Convert from milliseconds to seconds when values are large enough.
        if 'ms' in timestamp_column.lower() or df['timestamp'].max() > 10000:
            df['timestamp'] = df['timestamp'] / 1000.0

        df['timestamp'] = df['timestamp'] - df['timestamp'].min()
    else:
        df['timestamp'] = pd.to_datetime(df[timestamp_column], errors='coerce')
        df['timestamp'] = df['timestamp'].dt.to_pydatetime()

    if timestamp_column != 'timestamp':
        df = df.drop(columns=[timestamp_column])
    df = df.dropna(subset=['timestamp'])

    sensor_column = find_sensor_column(df)
    numeric_columns = df.select_dtypes(include='number').columns.tolist()

    if sensor_column and len(numeric_columns) == 1:
        value_column = numeric_columns[0]
        df = df.rename(columns={sensor_column: 'sensor', value_column: 'value'})
        df['sensor'] = df['sensor'].astype(str)
        return 'long', df[['timestamp', 'sensor', 'value']]

    if sensor_column and len(numeric_columns) > 1:
        df = df.rename(columns={sensor_column: 'sensor'})
        return 'long', df

    if len(numeric_columns) >= 1:
        numeric_columns = [c for c in numeric_columns if c != 'timestamp']
        if not numeric_columns:
            raise ValueError('No numeric sensor values found in the uploaded CSV.')
        return 'wide', df[['timestamp'] + numeric_columns]

    raise ValueError('Unable to identify sensor values in the uploaded CSV.')


def format_metric(value):
    if pd.isna(value):
        return 'n/a'
    if isinstance(value, float):
        return f'{value:,.2f}'
    return str(value)


# -----------------------------------------------------------------------------
# Draw the page.

def main():
    st.title(':satellite: Sensor data dashboard')

    st.write(
        'Upload a CSV file with timestamped sensor readings and explore the values over time. '
        'The uploader supports drag-and-drop or browsing to your local file system.'
    )

    uploaded_file = st.file_uploader(
        'Upload sensor data CSV',
        type=['csv'],
        help='Drag and drop a CSV file with sensor readings.',
    )

    if uploaded_file is None:
        st.info(
            'Drop your sensor CSV file above to begin. The data should include a timestamp column and either one or more numeric sensor/value columns, or a sensor identifier with a value column.'
        )
        st.markdown(
            '''
**Example layouts:**
- `timestamp, sensor_id, value`
- `timestamp, temperature, humidity, pressure`
- `datetime, device, measurement`
            '''
        )
        return

    try:
        sensor_df = load_sensor_data(uploaded_file)
        data_type, sensor_df = normalize_sensor_data(sensor_df)
    except Exception as error:
        st.error(f'Could not read sensor data: {error}')
        return

    min_timestamp = sensor_df['timestamp'].min()
    max_timestamp = sensor_df['timestamp'].max()
    timestamp_is_numeric = pd.api.types.is_numeric_dtype(sensor_df['timestamp'])

    selected_range = st.slider(
        'Select the time range to display',
        min_value=min_timestamp,
        max_value=max_timestamp,
        value=(min_timestamp, max_timestamp),
        format='%.1f' if timestamp_is_numeric else 'YYYY-MM-DD HH:mm',
    )

    if data_type == 'long':
        if 'sensor' not in sensor_df.columns:
            sensor_df['sensor'] = 'sensor'
        sensors = sensor_df['sensor'].unique().tolist()
        selected_sensors = st.multiselect(
            'Sensors to plot',
            sensors,
            default=sensors[:3],
        )
        filtered = sensor_df[
            (sensor_df['timestamp'] >= selected_range[0]) &
            (sensor_df['timestamp'] <= selected_range[1]) &
            (sensor_df['sensor'].isin(selected_sensors))
        ]

        groups = group_long_sensors(selected_sensors)
        st.header('Sensor readings over time', divider='gray')
        for title, group_sensors in groups:
            if not group_sensors:
                continue
            group_filtered = filtered[filtered['sensor'].isin(group_sensors)]
            if group_filtered.empty:
                continue
            st.subheader(title)
            st.line_chart(
                group_filtered,
                x='timestamp',
                y='value',
                color='sensor',
            )

        metric_label = 'Value'
    else:
        value_columns = [c for c in sensor_df.columns if c != 'timestamp']
        selected_sensors = st.multiselect(
            'Sensors to plot',
            value_columns,
            default=value_columns[:6],
        )
        filtered = sensor_df[
            (sensor_df['timestamp'] >= selected_range[0]) &
            (sensor_df['timestamp'] <= selected_range[1])
        ]

        groups = group_value_columns(selected_sensors)
        st.header('Sensor readings over time', divider='gray')

        for title, group_cols in groups:
            if not group_cols:
                continue
            chart_df = filtered.set_index('timestamp')[group_cols]
            if chart_df.empty:
                continue
            st.subheader(f'{title} readings')
            st.line_chart(chart_df)

        metric_label = 'Sensor value'

    st.markdown('---')

    cols = st.columns(4)

    with cols[0]:
        st.metric('Sensors selected', len(selected_sensors))
    with cols[1]:
        st.metric('Time range start', format_time_value(selected_range[0]))
    with cols[2]:
        st.metric('Time range end', format_time_value(selected_range[1]))
    with cols[3]:
        st.metric('Data points', len(filtered))

    if not filtered.empty:
        if data_type == 'long':
            min_value = filtered['value'].min()
            max_value = filtered['value'].max()
            avg_value = filtered['value'].mean()
        else:
            flat_values = filtered[selected_sensors].stack()
            min_value = flat_values.min()
            max_value = flat_values.max()
            avg_value = flat_values.mean()

        stats_cols = st.columns(3)
        with stats_cols[0]:
            st.metric(f'Min {metric_label}', format_metric(min_value))
        with stats_cols[1]:
            st.metric(f'Average {metric_label}', format_metric(avg_value))
        with stats_cols[2]:
            st.metric(f'Max {metric_label}', format_metric(max_value))


if __name__ == '__main__':
    main()
