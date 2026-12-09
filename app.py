import bisect
import json
import math
import os
from datetime import datetime

import joblib
import pandas as pd
from flask import Flask, render_template, request

app = Flask(__name__)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))   # works from any folder
model = joblib.load(os.path.join(BASE_DIR, 'model.joblib'))
with open(os.path.join(BASE_DIR, 'metadata.json'), encoding='utf-8') as f:
    meta = json.load(f)

# Main form fields. The first three are the inputs that drive the Decision Tree
# the most (see feature importance in the report), so they come first.
ESSENTIAL_FIELDS = [
    'R_Claims_history',
    'Lapse',
    'Policies_in_force',
    'N_claims_history',
    'Seniority',
    'Type_fuel',
    'Second_driver',
]

# Optional details shown in the collapsible section, in display order.
# Everything else is NOT shown: the Decision Tree gives it zero importance
# (only R_Claims_history, Lapse, Policies_in_force, Date_last_renewal and Seniority
# are used), so those inputs silently use the training default (median / first
# category) from read_inputs. Date_last_renewal is kept because the tree uses it.
OPTIONAL_FIELDS = [
    'Type_risk',
    'Year_matriculation',
    'Value_vehicle',
    'Premium',
    'Area',
    'Payment',
    'Date_last_renewal',
]

# ---- Currency -------------------------------------------------------------
# The dataset stores money in euros. Rates are units per 1 EUR, from the European
# Central Bank reference rates of 7 Dec 2026. Update RATES and RATE_DATE together.
# "OTHER" lets the user enter a rate for any currency not listed.
RATE_DATE = '7 Dec 2026'
RATES = """EUR Euro 1|USD US dollar 1.0865|JPY Japanese yen 174.31|CZK Czech koruna 24.387
DKK Danish krone 7.4734|GBP Pound sterling 0.83670|HUF Hungarian forint 369.35|PLN Polish zloty 4.4300
RON Romanian leu 5.3491|SEK Swedish krona 11.2140|CHF Swiss franc 0.9259|ISK Icelandic krona 137.00
NOK Norwegian krone 10.7440|TRY Turkish lira 55.4345|AUD Australian dollar 1.6482|BRL Brazilian real 6.1798
CAD Canadian dollar 1.5447|CNY Chinese yuan 7.2423|HKD Hong Kong dollar 8.5116|IDR Indonesian rupiah 19963.79
ILS Israeli shekel 3.5820|INR Indian rupee 100.7510|KRW South Korean won 1425.84|MXN Mexican peso 21.5174
MYR Malaysian ringgit 4.5231|NZD New Zealand dollar 2.0119|PHP Philippine peso 69.724|SGD Singapore dollar 1.4051
THB Thai baht 36.783|ZAR South African rand 18.9007"""
SYMBOLS = {'EUR': '\u20ac', 'PHP': '\u20b1'}


def make_currency(code, name, rate):
    return {'symbol': SYMBOLS.get(code, code + ' '), 'name': f'{name} ({code})', 'rate': rate}


CURRENCIES = {}
for entry in RATES.replace('\n', '|').split('|'):
    code, rest = entry.split(' ', 1)
    name, rate = rest.rsplit(' ', 1)
    CURRENCIES[code] = make_currency(code, name, float(rate))
CURRENCIES = dict(sorted(CURRENCIES.items(), key=lambda c: c[1]['name']))
CURRENCY_FIELDS = {'Value_vehicle', 'Premium'}


def get_currency(form):
    """Return (code, currency, error) for the user's choice."""
    code = form.get('currency', 'PHP')
    if code == 'OTHER':
        try:
            rate = float(form.get('custom_rate', ''))
        except ValueError:
            rate = 0
        if not (math.isfinite(rate) and 0 < rate <= 1e12):
            return code, None, 'Enter an exchange rate greater than 0 for your currency.'
        return code, {'symbol': '', 'name': 'Other currency', 'rate': rate}, None
    if code not in CURRENCIES:
        code = 'PHP'
    return code, CURRENCIES[code], None


def money(eur_amount, c):
    """Format an amount stored in euros in the chosen currency."""
    return f"{c['symbol']}{eur_amount * c['rate']:,.0f}"


# Cut points the Decision Tree uses on R_Claims_history (claims / years). They decide which
# dropdown option the "Not sure? Calculate it" helper selects. If the model is retrained,
# update these four numbers (see the tree in the report) and the option labels in NUMERIC_CHOICES.
R_CLAIMS_CUTS = [0.085, 0.345, 0.985, 1.015]

# Fields shown in the result box as the "main factors" behind the estimate
KEY_FACTORS = ['R_Claims_history', 'Lapse', 'Policies_in_force']

# Numeric coded fields that should be shown as a dropdown with real meanings.
# NOTE: meanings follow the source dataset description (Lledo & Pavia, 2024).
NUMERIC_CHOICES = {
    'Area': [('0', 'Rural'), ('1', 'Urban')],
    'Second_driver': [('0', 'No (main driver only)'), ('1', 'Yes (second driver listed)')],
    'Payment': [('0', 'Annual payment'), ('1', 'Half-yearly payment')],
    'Distribution_channel': [('0', 'Agent'), ('1', 'Broker')],
    'Type_risk': [('1', 'Motorbike'), ('2', 'Van'), ('3', 'Passenger car'), ('4', 'Agricultural vehicle')],
    # Count-style fields: words instead of typing numbers (the number is sent to the model)
    'Lapse': [('0', 'None'), ('1', 'Once'), ('2', 'Twice'), ('3', '3 times'), ('4', '4 times'), ('5', '5 times')],
    'N_claims_history': [('0', 'None'), ('1', '1 claim'), ('2', '2 claims'), ('3', '3 claims'),
                         ('4', '4 claims'), ('5', '5 or more claims')],
    'Policies_in_force': [('1', 'Only 1 policy'), ('2', '2 policies'), ('3', '3 or more policies')],
    # Labels follow the tree's actual split points on R_Claims_history (0.085, 0.345, 0.985, 1.015)
    'R_Claims_history': [('0', 'None (0)'),
                         ('0.1', 'Low (about 0.1 - 0.3)'),
                         ('0.5', 'Medium (about 0.4 - 0.9)'),
                         ('1', 'About 1 claim per year'),
                         ('1.5', 'More than 1 claim per year')],
}

# Fields that naturally take decimal values in everyday use
DECIMAL_FIELDS = {
    'Value_vehicle',
    'Premium',
    'Length',
    'Weight',
    'R_Claims_history',
}

# Fields that users naturally think of as whole numbers (integers)
INTEGER_FIELDS = {
    'Year_matriculation',
    'N_claims_history',
    'Seniority',
    'Policies_in_force',
    'Max_policies',
    'Max_products',
    'Lapse',
    'Type_risk',
    'Power',
    'Cylinder_capacity',
    'N_doors',
}

DATE_COLS = {
    'Date_start_contract',
    'Date_last_renewal',
    'Date_next_renewal',
    'Date_birth',
    'Date_driving_licence',
}


def parse_date(text):
    """Accept the browser's date value (YYYY-MM-DD) or the dataset's d/m/yyyy text."""
    for fmt in ('%Y-%m-%d', '%d/%m/%Y'):
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            pass
    return None


def date_bounds(options):
    """Earliest and latest training date, as YYYY-MM-DD."""
    days = [d for d in (parse_date(o) for o in options) if d]
    if not days:
        return '', ''
    return min(days).strftime('%Y-%m-%d'), max(days).strftime('%Y-%m-%d')


def nearest_category(d, options):
    """Training dates are text such as '1/8/2017' or '25/04/2017' (zero-padding varies).
    Use an exact match if one exists; otherwise the neighbouring category in the
    alphabetical order the model's encoder uses. `options` is sorted in metadata.json."""
    variants = {f'{d.day}/{d.month}/{d.year}', f'{d.day:02d}/{d.month:02d}/{d.year}',
                f'{d.day}/{d.month:02d}/{d.year}', f'{d.day:02d}/{d.month}/{d.year}'}
    for v in variants:
        if v in options:
            return v
    i = bisect.bisect_left(options, f'{d.day}/{d.month}/{d.year}')
    return options[min(i, len(options) - 1)]


LABELS = {
    'Year_matriculation': 'Car Year',
    'Value_vehicle': 'Estimated Car Value',
    'Type_fuel': 'Fuel Type',
    'N_claims_history': 'Past Insurance Claims',
    'Seniority': 'Years with Policy',
    'Second_driver': 'Second Driver on Policy?',
    'Power': 'Engine Power',
    'Cylinder_capacity': 'Engine Size (cc)',
    'N_doors': 'Number of Doors',
    'Length': 'Car Length',
    'Weight': 'Car Weight',
    'Date_birth': 'Driver Birth Period',
    'Date_driving_licence': 'License Issue Period',
    'Area': 'Area',
    'R_Claims_history': 'Claims per Year (History)',
    'Policies_in_force': 'Active Policies',
    'Max_policies': 'Most Policies Held at Once',
    'Max_products': 'Most Products Held at Once',
    'Premium': 'Insurance Payment Amount',
    'Type_risk': 'Vehicle Type',
    'Distribution_channel': 'Sold Through',
    'Payment': 'Payment Frequency',
    'Lapse': 'Lapsed Policies',
    'Date_start_contract': 'Contract Start Period',
    'Date_last_renewal': 'Last Renewal Date',
    'Date_next_renewal': 'Next Renewal Period',
}

HINTS = {
    'Date_last_renewal': 'Pick the date of the most recent renewal, or leave it blank to use the default.',
    'Type_risk': 'What kind of vehicle is insured.',
    'Area': 'Where the policyholder lives.',
    'Payment': 'How often the premium is paid.',
    'Premium': 'Yearly insurance payment.',
    'R_Claims_history': 'Claims filed divided by years on the policy. This has the greatest effect on the estimate.',
    'Lapse': 'How many of the customer\'s policies have lapsed. This affects the estimate.',
    'Policies_in_force': 'Number of policies currently active with the insurer.',
    'Year_matriculation': 'Year the car was first registered (whole number).',
    'Value_vehicle': 'Rough value of your car (decimals allowed, e.g., 17750.00).',
    'Type_fuel': 'Main fuel type your car uses.',
    'N_claims_history': 'How many claims were filed in the past.',
    'Seniority': 'How many years this policy has been active.',
    'Second_driver': 'Is another driver listed on this policy?',
}

OPTION_LABELS = {
    'Type_fuel': {
        'd': 'Diesel',
        'p': 'Petrol / Gasoline',
        'e': 'Electric / Hybrid',
    },
    'Second_driver': {
        '0': 'No (Main driver only)',
        '1': 'Yes (Includes second driver)',
    },
    'Area': {
        '0': 'Standard Area (Default)',
        '1': 'Alternate Area',
    },
    'Payment': {
        '0': 'Standard Payment',
        '1': 'Installment / Other',
    },
    'Distribution_channel': {
        '0.0': 'Standard Channel',
        '1.0': 'Alternative Channel',
    },
}


def get_label(col):
    return LABELS.get(col, col.replace('_', ' ').title())


def format_num_value(col, val):
    num = float(val)
    if col in INTEGER_FIELDS:
        return str(int(round(num)))
    if col == 'Value_vehicle' or col == 'Premium':
        return f"{num:.2f}"
    if col == 'Weight':
        return f"{num:.1f}"
    return f"{num:.2f}".rstrip('0').rstrip('.')


def get_hint(col, is_numeric=False, info=None):
    if col in HINTS:
        return HINTS[col]
    if col in DATE_COLS:
        return 'Simplified choice — keep Default unless you want a specific period.'
    if col in NUMERIC_CHOICES:
        return 'Choose one.'
    if is_numeric and info is not None:
        med_str = format_num_value(col, info['median'])
        min_str = format_num_value(col, info['min'])
        max_str = format_num_value(col, info['max'])
        return f"Default: {med_str} (Range: {min_str} – {max_str})"
    return 'Optional — keep Default if unsure.'


def build_friendly_options(col, options):
    """Turn huge raw lists (like hundreds of dates) into short, convenient choices
    that still map back to exact values in metadata.json."""
    if not options:
        return []

    if col in DATE_COLS:
        choices = [{'value': options[0], 'text': f'{options[0]} (default)'}]
        n = len(options)
        if n > 3:
            mid_opt = options[n // 2]
            late_opt = options[-1]
            choices.append({'value': mid_opt, 'text': mid_opt})
            if late_opt != mid_opt and late_opt != options[0]:
                choices.append({'value': late_opt, 'text': late_opt})
        return choices

    col_map = OPTION_LABELS.get(col, {})
    friendly = []
    for idx, opt in enumerate(options):
        opt_str = str(opt)
        if opt_str in col_map:
            text = col_map[opt_str]
        else:
            cleaned = opt_str.replace('_', ' ').title()
            text = f"{cleaned} (Default)" if idx == 0 else cleaned
        friendly.append({'value': opt_str, 'text': text})
    return friendly


def money_used(form, row):
    """What the user typed for each amount, with its euro equivalent."""
    code, c, _ = get_currency(form)
    used = []
    for col in ['Value_vehicle', 'Premium']:
        raw = form.get(col, '').strip()
        if raw == '' or col not in row or c is None:
            continue
        used.append({'label': get_label(col), 'typed': f"{c['symbol']}{float(raw):,.2f}",
                     'euro': f"\u20ac{row[col]:,.2f}", 'same': code == 'EUR'})
    return used


def choices_for(col, info):
    """Dropdown options for coded numeric fields, or None for a plain number box.
    The default is the training median so an untouched form matches the old behavior."""
    if col not in NUMERIC_CHOICES:
        return None
    # default = the option closest to the training median
    best = min(NUMERIC_CHOICES[col], key=lambda c: abs(float(c[0]) - float(info['median'])))[0]
    return [{'value': v, 'text': t, 'default': v == best} for v, t in NUMERIC_CHOICES[col]]


def choice_text(col, value):
    """Show the same words the user picked instead of the coded number."""
    for v, text in NUMERIC_CHOICES.get(col, []):
        if float(v) == float(value):
            return text
    return format_num_value(col, value)


def probability_text(prob):
    """A tree leaf can be exactly 0 or 1; never present that as certainty."""
    if prob < 0.01:
        return 'under 1%'
    if prob > 0.99:
        return 'over 99%'
    return f'{prob * 100:.1f}%'


def risk_level(prob):
    if prob < meta['thresholds']['low']:
        return 'Low'
    if prob < meta['thresholds']['high']:
        return 'Medium'
    return 'High'


def read_inputs(form):
    row, errors = {}, []
    _, cur, cur_error = get_currency(form)
    if cur_error and any(form.get(f, '').strip() for f in CURRENCY_FIELDS):
        errors.append(cur_error)

    for col, info in meta['numeric'].items():
        raw = form.get(col, '').strip()
        if raw == '':
            row[col] = float(info['median'])
            continue
        try:
            value = float(raw)
        except ValueError:
            errors.append(f"Please enter a valid number for {get_label(col)}.")
            continue
        if col in CURRENCY_FIELDS:
            if cur is None:
                continue
            value = value / cur['rate']      # typed currency -> euros for the model
            if not info['min'] <= value <= info['max']:
                errors.append(f"{get_label(col)} must be between {money(info['min'], cur)} "
                              f"and {money(info['max'], cur)}.")
                continue
        elif not info['min'] <= value <= info['max']:
            min_str = format_num_value(col, info['min'])
            max_str = format_num_value(col, info['max'])
            errors.append(f"{get_label(col)} must be between {min_str} and {max_str}.")
            continue
        row[col] = value

    for col, options in meta['categorical'].items():
        options_str = [str(o) for o in options]
        default_opt = options_str[0]
        value = form.get(col, default_opt).strip()
        if value == '':
            value = default_opt
        # A date picked in the browser becomes a date text the model knows
        if col in DATE_COLS and value not in options_str:
            d = parse_date(value)
            lo, hi = date_bounds(options_str)
            if d is None or not (lo <= d.strftime('%Y-%m-%d') <= hi):
                errors.append(f"Please pick a date between {lo} and {hi} for {get_label(col)}.")
                continue
            value = nearest_category(d, options_str)
        if value not in options_str:
            errors.append(f"Please choose a valid option for {get_label(col)}.")
            continue
        row[col] = value

    return row, errors


def money_info(col, info):
    """Default and limits in euros; the page converts them to the chosen currency."""
    if col not in CURRENCY_FIELDS:
        return None
    return {k: info[k] for k in ('median', 'min', 'max')}


def build_field_lists():
    essential_fields = []
    optional_numeric = []
    optional_categorical = []

    for col in ESSENTIAL_FIELDS:
        if col in meta['numeric']:
            info = meta['numeric'][col]
            essential_fields.append({
                'kind': 'numeric',
                'col': col,
                'label': get_label(col),
                'hint': get_hint(col, is_numeric=True, info=info),
                'min': format_num_value(col, info['min']),
                'max': format_num_value(col, info['max']),
                'step': '0.01' if col in DECIMAL_FIELDS else '1',
                'default': format_num_value(col, info['median']),
                'choices': choices_for(col, info),
                'money': money_info(col, info),
            })
        elif col in meta['categorical']:
            options = meta['categorical'][col]
            friendly_opts = build_friendly_options(col, options)
            essential_fields.append({
                'kind': 'categorical',
                'col': col,
                'label': get_label(col),
                'hint': get_hint(col, is_numeric=False),
                'options': friendly_opts,
                'default': friendly_opts[0]['value'] if friendly_opts else '',
            })

    for col, info in meta['numeric'].items():
        if col not in ESSENTIAL_FIELDS and col in OPTIONAL_FIELDS:
            optional_numeric.append({
                'col': col,
                'label': get_label(col),
                'hint': get_hint(col, is_numeric=True, info=info),
                'min': format_num_value(col, info['min']),
                'max': format_num_value(col, info['max']),
                'step': '0.01' if col in DECIMAL_FIELDS else '1',
                'default': format_num_value(col, info['median']),
                'choices': choices_for(col, info),
                'money': money_info(col, info),
            })

    for col, options in meta['categorical'].items():
        if col not in ESSENTIAL_FIELDS and col in OPTIONAL_FIELDS:
            friendly_opts = build_friendly_options(col, options)
            lo, hi = date_bounds([str(o) for o in options]) if col in DATE_COLS else ('', '')
            optional_categorical.append({
                'col': col,
                'label': get_label(col),
                'hint': get_hint(col, is_numeric=False),
                'options': friendly_opts,
                'default': friendly_opts[0]['value'] if friendly_opts else '',
                'is_date': col in DATE_COLS,
                'date_min': lo,
                'date_max': hi,
            })

    optional_numeric.sort(key=lambda f: OPTIONAL_FIELDS.index(f['col']))
    optional_categorical.sort(key=lambda f: OPTIONAL_FIELDS.index(f['col']))
    return essential_fields, optional_numeric, optional_categorical


@app.route('/', methods=['GET', 'POST'])
def index():
    result, errors, values = None, [], {}
    currency = 'PHP'
    if request.method == 'POST':
        values = request.form.to_dict()
        currency = get_currency(values)[0]
        row, errors = read_inputs(request.form)
        if not errors:
            prob = float(model.predict_proba(pd.DataFrame([row]))[0, 1])
            result = {
                'level': risk_level(prob),
                'probability': probability_text(prob),
                'meter': round(prob * 100, 1),
                'model': meta['model_name'],
                'money_used': money_used(request.form, row),
                'factors': [
                    {'label': get_label(c), 'value': choice_text(c, row[c])}
                    for c in KEY_FACTORS if c in row
                ],
            }

    essential_fields, optional_numeric, optional_categorical = build_field_lists()
    return render_template(
        'index.html',
        meta=meta,
        currencies=CURRENCIES,
        rate_date=RATE_DATE,
        cuts={k: round(v * 100, 1) for k, v in meta['thresholds'].items()},
        currency=currency,
        r_cuts=R_CLAIMS_CUTS,
        result=result,
        errors=errors,
        values=values,
        essential_fields=essential_fields,
        optional_numeric=optional_numeric,
        optional_categorical=optional_categorical,
    )


if __name__ == '__main__':
    # Debug mode exposes an interactive console, so it is OFF by default.
    # For development only:  set FLASK_DEBUG=1  (Windows: set FLASK_DEBUG=1)
    app.run(debug=os.environ.get('FLASK_DEBUG') == '1')
