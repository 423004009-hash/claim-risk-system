"""Run this file. Adds accounts, client profiles and verification around app.py."""
import io, os, re, secrets, sqlite3, sys, time
from datetime import date, datetime
from urllib.parse import urlparse

import pandas as pd
import pytesseract
from PIL import Image, ImageOps
from flask import abort, flash, g, redirect, render_template, request, session, url_for
from werkzeug.security import check_password_hash, generate_password_hash

from app import app, meta, model, read_inputs, risk_level

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, 'instance')
UPLOADS = os.path.join(DATA, 'uploads')
os.makedirs(UPLOADS, exist_ok=True)
DB = os.path.join(DATA, 'clients.db')
MODEL_TYPES = ['Motorbike', 'Van', 'Passenger car', 'Agricultural vehicle']
TYPES = MODEL_TYPES + ['SUV', 'Pickup', 'Truck', 'Bus', 'Tricycle', 'Jeepney', 'Trailer', 'Other']
MAX_TRIES = 3

app.config.update(SECRET_KEY=os.environ.get('SECRET_KEY') or secrets.token_hex(32),
                  MAX_CONTENT_LENGTH=10 * 1024 * 1024, SESSION_COOKIE_SAMESITE='Lax')

SCHEMA = """
CREATE TABLE IF NOT EXISTS users(id INTEGER PRIMARY KEY, email TEXT UNIQUE, password TEXT,
 role TEXT DEFAULT 'client', name TEXT, birth TEXT, address TEXT, phone TEXT,
 license_no TEXT, expiry TEXT, plate TEXT, vehicle_type TEXT, vehicle_year TEXT,
 email_ok INTEGER DEFAULT 0, status TEXT DEFAULT 'Unverified', reason TEXT DEFAULT '',
 tries INTEGER DEFAULT 0, method TEXT, reviewer TEXT, verified_at TEXT,
 license_file TEXT, orcr_file TEXT);
CREATE TABLE IF NOT EXISTS assessments(id INTEGER PRIMARY KEY, user_id INTEGER,
 made_at TEXT, probability REAL, level TEXT);
"""

def db():
    if 'db' not in g:
        g.db = sqlite3.connect(DB)
        g.db.row_factory = sqlite3.Row
    return g.db

@app.teardown_appcontext
def close_db(_):
    if 'db' in g:
        g.db.close()

with sqlite3.connect(DB) as c:
    c.executescript(SCHEMA)

def run(sql, *args):
    cur = db().execute(sql, args)
    db().commit()
    return cur

def one(sql, *args):
    return db().execute(sql, args).fetchone()

def me():
    return one('SELECT * FROM users WHERE id=?', session.get('uid'))

def page(view, **kw):
    return render_template('portal.html', view=view, user=me(), types=TYPES, model_types=MODEL_TYPES, **kw)

@app.before_request
def guard():
    origin = request.headers.get('Origin')
    if request.method == 'POST' and origin and urlparse(origin).netloc != request.host:
        abort(403)
    if request.endpoint not in ('login', 'signup', 'static') and not me():
        return redirect(url_for('login'))

@app.after_request
def save_assessment(resp):
    """Save every successful estimate made on the original estimator page."""
    if request.path == '/' and request.method == 'POST' and resp.status_code == 200:
        row, errors = read_inputs(request.form)
        if not errors and me():
            p = float(model.predict_proba(pd.DataFrame([row]))[0, 1])
            run('INSERT INTO assessments(user_id,made_at,probability,level) VALUES(?,?,?,?)',
                session['uid'], datetime.now().isoformat(' ', 'minutes'), p, risk_level(p))
    return resp

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        email, pw = request.form['email'].strip().lower(), request.form['password']
        if '@' not in email or len(pw) < 8:
            flash('Enter a valid email and a password of at least 8 characters.')
        else:
            try:
                session['uid'] = run('INSERT INTO users(email,password) VALUES(?,?)',
                                     email, generate_password_hash(pw)).lastrowid
                return redirect(url_for('profile'))
            except sqlite3.IntegrityError:
                flash('That email is already registered.')
    return page('signup')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        u = one('SELECT * FROM users WHERE email=?', request.form['email'].strip().lower())
        if u and check_password_hash(u['password'], request.form['password']):
            session.clear()
            session['uid'] = u['id']
            return redirect(url_for('review' if u['role'] == 'staff' else 'profile'))
        flash('Wrong email or password.')
    return page('login')

@app.route('/logout', methods=['POST'])
def logout():
    session.clear()
    return redirect(url_for('login'))

@app.route('/profile', methods=['GET', 'POST'])
def profile():
    fields = ['name', 'birth', 'address', 'phone', 'license_no', 'expiry', 'plate', 'vehicle_type', 'vehicle_year']
    if request.method == 'POST':
        v = {f: request.form.get(f, '').strip() for f in fields}
        try:
            born, _ = date.fromisoformat(v['birth']), date.fromisoformat(v['expiry'])
            ok = all(v.values()) and v['vehicle_type'] in TYPES and born < date.today() \
                 and 1900 <= int(v['vehicle_year']) <= date.today().year + 1
        except ValueError:
            ok = False
        if ok:
            # Changed details must be verified again
            run(f"UPDATE users SET {','.join(f + '=?' for f in fields)}, status='Unverified', reason='', "
                "tries=0, method=NULL, reviewer=NULL, verified_at=NULL WHERE id=?",
                *v.values(), session['uid'])
            flash('Profile saved.')
        else:
            flash('Complete every field with realistic dates and year.')
        return redirect(url_for('profile'))
    history = db().execute('SELECT * FROM assessments WHERE user_id=? ORDER BY id DESC', (session['uid'],)).fetchall()
    return page('profile', history=history)

@app.route('/otp', methods=['POST'])
def otp():
    code = request.form.get('code', '').strip()
    if not code:
        new = f'{secrets.randbelow(10**6):06d}'
        session['otp'] = [generate_password_hash(new), time.time() + 300, 0]
        print(f"DEMO OTP for {me()['email']}: {new}", flush=True)   # replace with real email
        flash('Code sent (demo: look at the server terminal).')
    else:
        h, until, n = session.get('otp') or ['', 0, 0]
        if n < 5 and time.time() < until and check_password_hash(h, code):
            run('UPDATE users SET email_ok=1 WHERE id=?', session['uid'])
            session.pop('otp')
            flash('Email confirmed.')
        else:
            if h:
                session['otp'] = [h, until, n + 1]
            flash('Wrong or expired code.')
    return redirect(url_for('profile'))

def squash(s):
    return re.sub(r'[^A-Z0-9]', '', s.upper())

def alike(s):
    """Treat characters OCR often confuses as the same."""
    return squash(s).translate(str.maketrans('OIL', '011'))

def read_image(upload):
    img = Image.open(io.BytesIO(upload.read()))
    img = ImageOps.exif_transpose(img).convert('RGB')
    name = secrets.token_hex(16) + '.png'
    img.save(os.path.join(UPLOADS, name))
    return name, pytesseract.image_to_string(ImageOps.grayscale(img))

def has_date(text, iso):
    d = date.fromisoformat(iso)
    forms = ['%Y-%m-%d', '%m-%d-%Y', '%d-%m-%Y', '%d %b %Y', '%b %d %Y', '%B %d %Y']
    return any(squash(d.strftime(f)) in squash(text) for f in forms)

def set_status(uid, status, reason='', method=None, reviewer=None):
    when = datetime.now().isoformat(' ', 'minutes') if status == 'Verified' else None
    run('UPDATE users SET status=?,reason=?,method=?,reviewer=?,verified_at=? WHERE id=?',
        status, reason, method, reviewer, when, uid)

@app.route('/verify', methods=['POST'])
def verify():
    u = me()
    lic, orcr = request.files.get('license'), request.files.get('orcr')
    if not (u['name'] and u['email_ok']):
        flash('Save your profile and confirm your email first.')
    elif u['status'] in ('Verified', 'Pending') or u['tries'] >= MAX_TRIES:
        flash('No more automatic attempts are available for these details.')
    elif not (lic and orcr):
        flash('Upload both images.')
    else:
        try:
            (lf, lt), (of, ot) = read_image(lic), read_image(orcr)
        except pytesseract.TesseractNotFoundError:
            flash('Tesseract OCR is not installed on the server.')
            return redirect(url_for('profile'))
        except (OSError, Image.DecompressionBombError):
            flash('Use clear JPG or PNG images.')
            return redirect(url_for('profile'))
        run('UPDATE users SET license_file=?,orcr_file=?,tries=tries+1 WHERE id=?', lf, of, u['id'])
        dup = one("SELECT 1 FROM users WHERE id!=? AND status='Verified' AND "
                  "(upper(license_no)=upper(?) OR upper(plate)=upper(?))", u['id'], u['license_no'], u['plate'])
        checks = {
            'name': all(squash(w) in squash(lt) for w in u['name'].split()),
            'birth date': has_date(lt, u['birth']),
            'license number': alike(u['license_no']) in alike(lt),
            'expiry date': has_date(lt, u['expiry']),
            'plate number': alike(u['plate']) in alike(ot),
        }
        bad = [k for k, ok in checks.items() if not ok]
        if date.fromisoformat(u['expiry']) < date.today():
            set_status(u['id'], 'Rejected', 'License is expired.')
        elif dup:
            set_status(u['id'], 'Rejected', 'License or plate number belongs to another account.')
        elif bad:
            set_status(u['id'], 'Retry', 'Could not match: ' + ', '.join(bad))
        else:
            set_status(u['id'], 'Verified', method='Automatic')
    return redirect(url_for('profile'))

@app.route('/request-review', methods=['POST'])
def request_review():
    u = me()
    if u['status'] == 'Rejected' or (u['status'] == 'Retry' and u['tries'] >= MAX_TRIES):
        set_status(u['id'], 'Pending', u['reason'])
    return redirect(url_for('profile'))

def staff_only():
    if me()['role'] != 'staff':
        abort(403)

@app.route('/review', methods=['GET', 'POST'])
def review():
    staff_only()
    if request.method == 'POST':
        status = 'Verified' if request.form['decision'] == 'approve' else 'Rejected'
        target = one("SELECT * FROM users WHERE id=? AND status='Pending'", request.form['id'])
        if target:
            set_status(target['id'], status, '' if status == 'Verified' else 'Rejected by staff.',
                       'Manual', me()['email'])
        return redirect(url_for('review'))
    return page('review', clients=db().execute("SELECT * FROM users WHERE role='client'").fetchall())

@app.route('/document/<int:uid>/<kind>')
def document(uid, kind):
    from flask import send_from_directory
    staff_only()
    u = one('SELECT * FROM users WHERE id=?', uid)
    if not u or kind not in ('license', 'orcr') or not u[kind + '_file']:
        abort(404)
    return send_from_directory(UPLOADS, u[kind + '_file'])

if __name__ == '__main__':
    if len(sys.argv) == 4 and sys.argv[1] == 'add-staff':
        with app.app_context():
            run("INSERT INTO users(email,password,role) VALUES(?,?,'staff')",
                sys.argv[2].lower(), generate_password_hash(sys.argv[3]))
        print('Staff account created.')
    else:
        app.run(debug=False)
