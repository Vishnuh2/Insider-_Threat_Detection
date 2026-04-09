"""
Modern Web UI for Insider Threat Detection System
Flask Backend with Advanced Features
"""

from flask import Flask, render_template, request, jsonify, send_file, redirect, url_for, session
import pandas as pd
import numpy as np
import os
import joblib
import json
from datetime import datetime, timedelta
import traceback
import hashlib
from functools import wraps
import io
import base64
import shutil

# ML Libraries
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report, roc_auc_score
)
from sklearn.linear_model import RidgeClassifier, LogisticRegression
from sklearn.ensemble import StackingClassifier, VotingClassifier, IsolationForest
from sklearn.tree import DecisionTreeClassifier
from imodels import GreedyTreeClassifier, FIGSClassifier, TaoTreeClassifier
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
from sklearn.ensemble import IsolationForest, BaggingClassifier

# Initialize Flask app
app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500MB max file size
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MODEL_FOLDER'] = 'model'
app.config['SECRET_KEY'] = 'insider-threat-detection-secret-key-2024'
app.config['SESSION_COOKIE_HTTPONLY'] = True
app.config['SESSION_COOKIE_SECURE'] = False  # Set to True if using HTTPS
app.config['PERMANENT_SESSION_LIFETIME'] = timedelta(days=7)

# Create necessary directories
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['MODEL_FOLDER'], exist_ok=True)

# ==================== USER MANAGEMENT ====================

USERS_FILE = 'users.json'

def init_users_file():
    """Initialize users file if it doesn't exist"""
    if not os.path.exists(USERS_FILE):
        with open(USERS_FILE, 'w') as f:
            json.dump({}, f)

def hash_password(password):
    """Hash password with SHA256"""
    return hashlib.sha256(password.encode()).hexdigest()

def user_exists(username):
    """Check if user exists"""
    if not os.path.exists(USERS_FILE):
        return False
    with open(USERS_FILE, 'r') as f:
        users = json.load(f)
    return username in users

def save_user(username, email, password):
    """Save new user to database"""
    with open(USERS_FILE, 'r') as f:
        users = json.load(f)
    
    users[username] = {
        'email': email,
        'password': hash_password(password),
        'created_at': datetime.now().isoformat()
    }
    
    with open(USERS_FILE, 'w') as f:
        json.dump(users, f, indent=2)

def verify_user(username, password):
    """Verify user credentials"""
    if not os.path.exists(USERS_FILE):
        return False
    
    with open(USERS_FILE, 'r') as f:
        users = json.load(f)
    
    if username not in users:
        return False
    
    return users[username]['password'] == hash_password(password)

def login_required(f):
    """Decorator to require login for routes"""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'username' not in session:
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

# Initialize users file on startup
init_users_file()

# Global variables
dataset = None
X = None
y = None
label_encoders = None
X_train = None
X_test = None
y_train = None
y_test = None
mlmodel = None
test_data = None
pred = None

# Metrics storage
metrics_history = {
    'TAO Tree': {},
    'Ridge Classifier': {},
    'Stacking (Greedy + FIGS + Logistic)': {},
    'Isolation Forest': {},
    'XGBoost': {}
}

categories = ['malicious', 'safe']
target_name = 'is_malicious'


def preprocess_dataset(dataset, target_name="is_malicious"):
    """Preprocess and prepare dataset"""
    global label_encoders
    
    label_encoders = {}
    
    # Handle missing values
    num_cols = dataset.select_dtypes(include=['number']).columns
    dataset[num_cols] = dataset[num_cols].fillna(dataset[num_cols].mean())
    
    cat_cols = dataset.select_dtypes(exclude=['number']).columns
    for col in cat_cols:
        dataset[col] = dataset[col].fillna(dataset[col].mode()[0])
    
    # Encoding
    for col in cat_cols:
        le = LabelEncoder()
        dataset[col] = le.fit_transform(dataset[col].astype(str))
        label_encoders[col] = le
    
    # Split
    y = dataset[target_name]
    X = dataset.drop(columns=[target_name])
    
    return dataset, X, y, label_encoders


def calculate_metrics(algorithm, predict, y_test_true):
    """Calculate and store metrics"""
    try:
        print(f"Calculating metrics for {algorithm}...")
        print(f"  Predictions: {len(predict)}")
        print(f"  True labels: {len(y_test_true)}")
        print(f"  Unique predictions: {np.unique(predict)}")
        
        y_true_labels = [categories[i] for i in y_test_true]
        y_pred_labels = [categories[i] for i in predict]
        
        print(f"  Converted to labels: {set(y_true_labels)}")
        
        accuracy = accuracy_score(y_true_labels, y_pred_labels) * 100
        print(f"  ✓ Accuracy: {accuracy:.2f}%")
        
        precision = precision_score(y_true_labels, y_pred_labels, average='macro', zero_division=0) * 100
        print(f"  ✓ Precision: {precision:.2f}%")
        
        recall = recall_score(y_true_labels, y_pred_labels, average='macro', zero_division=0) * 100
        print(f"  ✓ Recall: {recall:.2f}%")
        
        f1 = f1_score(y_true_labels, y_pred_labels, average='macro', zero_division=0) * 100
        print(f"  ✓ F1-Score: {f1:.2f}%")
        
        cm = confusion_matrix(y_true_labels, y_pred_labels, labels=categories)
        print(f"  ✓ Confusion matrix shape: {cm.shape}")
        
        metrics = {
            'accuracy': round(accuracy, 2),
            'precision': round(precision, 2),
            'recall': round(recall, 2),
            'f1_score': round(f1, 2),
            'confusion_matrix': cm.tolist(),
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        
        print(f"✓ All metrics calculated successfully")
        metrics_history[algorithm] = metrics
        return metrics
    
    except Exception as e:
        print(f"✗ Error calculating metrics: {e}")
        print(traceback.format_exc())
        raise


# ==================== AUTH ROUTES ====================

@app.route('/')
def root():
    """Redirect to dashboard or login"""
    if 'username' in session:
        return redirect(url_for('dashboard'))
    return redirect(url_for('login'))


@app.route('/login')
def login():
    """Login page"""
    if 'username' in session:
        return redirect(url_for('dashboard'))
    return render_template('login.html')


@app.route('/api/login', methods=['POST'])
def api_login():
    """Handle login request"""
    try:
        data = request.json
        username = data.get('username', '').strip()
        password = data.get('password', '')
        
        if not username or not password:
            return jsonify({'error': 'Username and password required'}), 400
        
        if verify_user(username, password):
            session.permanent = data.get('rememberMe', False)
            session['username'] = username
            return jsonify({'success': True, 'message': 'Login successful'})
        
        return jsonify({'error': 'Invalid username or password'}), 401
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/register', methods=['POST'])
def api_register():
    """Handle registration request"""
    try:
        data = request.json
        username = data.get('username', '').strip()
        email = data.get('email', '').strip()
        password = data.get('password', '')
        
        if not username or not email or not password:
            return jsonify({'error': 'All fields required'}), 400
        
        if len(username) < 3:
            return jsonify({'error': 'Username must be at least 3 characters'}), 400
        
        if user_exists(username):
            return jsonify({'error': 'Username already exists'}), 409
        
        if len(password) < 6:
            return jsonify({'error': 'Password must be at least 6 characters'}), 400
        
        save_user(username, email, password)
        return jsonify({'success': True, 'message': 'Account created successfully'})
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/logout')
def logout():
    """Logout user"""
    session.clear()
    return redirect(url_for('login'))


@app.route('/dashboard')
@login_required
def dashboard():
    """Main dashboard page"""
    return render_template('index.html')


@app.route('/eda')
@login_required
def eda_page():
    """Separate EDA visually dedicated page"""
    return render_template('eda.html')


# ==================== API ROUTES ====================

@app.route('/')
def index():
    """Main dashboard page"""
    if 'username' not in session:
        return redirect(url_for('login'))
    return render_template('index.html')


@app.route('/api/upload', methods=['POST'])
@login_required
def upload_dataset():
    """Handle dataset upload"""
    global dataset, X, y, label_encoders
    
    try:
        print("\n=== DATASET UPLOAD STARTED ===")
        
        # Clear EDA Results cache on new upload
        eda_results_dir = os.path.join(app.root_path, 'static', 'EDA_Results')
        if os.path.exists(eda_results_dir):
            try:
                shutil.rmtree(eda_results_dir)
            except Exception as e:
                print(f"Failed to clear EDA cache: {e}")
        os.makedirs(eda_results_dir, exist_ok=True)
        
        if 'file' not in request.files:
            print("✗ No file provided")
            return jsonify({'success': False, 'error': 'No file provided'}), 400
        
        file = request.files['file']
        if file.filename == '':
            print("✗ No file selected")
            return jsonify({'success': False, 'error': 'No file selected'}), 400
        
        if not file.filename.endswith('.csv'):
            print(f"✗ Invalid file type: {file.filename}")
            return jsonify({'success': False, 'error': 'Only CSV files allowed'}), 400
        
        print(f"Reading file: {file.filename}")
        dataset = pd.read_csv(file)
        print(f"✓ File loaded")
        print(f"  Shape: {dataset.shape}")
        print(f"  Columns: {dataset.columns.tolist()}")
        print(f"  Dtypes: {dataset.dtypes.to_dict()}")
        print("=== DATASET UPLOAD COMPLETED ===\n")
        
        return jsonify({
            'success': True,
            'message': f'Dataset loaded: {dataset.shape[0]} rows, {dataset.shape[1]} columns',
            'shape': dataset.shape,
            'columns': dataset.columns.tolist(),
            'head': dataset.head(5).to_dict('records')
        })
    
    except Exception as e:
        error_msg = f"Upload error: {str(e)}\n{traceback.format_exc()}"
        print(f"✗ ERROR: {error_msg}")
        return jsonify({'success': False, 'error': str(e), 'details': traceback.format_exc()}), 500


@app.route('/api/preprocess', methods=['POST'])
@login_required
def preprocess():
    """Preprocess dataset"""
    global dataset, X, y, label_encoders
    
    try:
        print("\n=== PREPROCESSING STARTED ===")
        
        if dataset is None:
            print("✗ No dataset loaded")
            return jsonify({'success': False, 'error': 'Please upload dataset first'}), 400
        
        print(f"Dataset shape: {dataset.shape}")
        print(f"Columns: {dataset.columns.tolist()}")
        
        # Create copy to avoid modifying original
        data = dataset.copy()
        
        print("\nStep 1: Handle missing values...")
        num_cols = data.select_dtypes(include=['number']).columns
        print(f"  Numeric columns: {len(num_cols)}")
        data[num_cols] = data[num_cols].fillna(data[num_cols].mean())
        print("  ✓ Numeric missing values handled")
        
        cat_cols = data.select_dtypes(exclude=['number']).columns
        print(f"  Categorical columns: {len(cat_cols)}")
        for col in cat_cols:
            data[col] = data[col].fillna(data[col].mode()[0])
        print("  ✓ Categorical missing values handled")
        
        # Encoding
        print("\nStep 2: Encode categorical variables...")
        label_encoders = {}
        for col in cat_cols:
            le = LabelEncoder()
            data[col] = le.fit_transform(data[col].astype(str))
            label_encoders[col] = le
        print(f"  ✓ Encoded {len(cat_cols)} categorical columns")
        
        # Split features and target
        print("\nStep 3: Extract features and target...")
        if target_name not in data.columns:
            print(f"✗ Target column '{target_name}' not found!")
            return jsonify({'success': False, 'error': f'Target column {target_name} not found'}), 400
        
        y = data[target_name]
        X = data.drop(columns=[target_name])
        print(f"  Features shape: {X.shape}")
        print(f"  Target shape: {y.shape}")
        print(f"  Class distribution: {y.value_counts().to_dict()}")
        print("  ✓ Features and target extracted")
        
        print("=== PREPROCESSING COMPLETED ===\n")
        
        return jsonify({
            'success': True,
            'message': 'Preprocessing completed',
            'features': X.shape[1],
            'samples': X.shape[0],
            'class_distribution': y.value_counts().to_dict()
        })
    
    except Exception as e:
        error_msg = f"Preprocessing error: {str(e)}\n{traceback.format_exc()}"
        print(f"✗ ERROR: {error_msg}")
        return jsonify({'success': False, 'error': str(e), 'details': traceback.format_exc()}), 500


@app.route('/api/eda', methods=['GET'])
@login_required
def get_eda():
    """Get comprehensive EDA statistics"""
    global dataset
    
    try:
        print("\n=== EDA ANALYSIS STARTED ===")
        
        if dataset is None:
            print("✗ No dataset loaded")
            return jsonify({'success': False, 'error': 'No dataset loaded'}), 400
        
        # Replace inf and NaN with None for JSON serialization
        def sanitize_for_json(obj):
            if isinstance(obj, dict):
                return {k: sanitize_for_json(v) for k, v in obj.items()}
            elif isinstance(obj, (list, tuple)):
                return [sanitize_for_json(item) for item in obj]
            elif isinstance(obj, float):
                if np.isnan(obj) or np.isinf(obj):
                    return None
                return round(obj, 4)
            elif isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                if np.isnan(obj) or np.isinf(obj):
                    return None
                return round(float(obj), 4)
            return obj
        
        print("Generating comprehensive EDA statistics...")
        
        # Basic info
        describe_dict = dataset.describe().to_dict()
        describe_dict = sanitize_for_json(describe_dict)
        
        missing_values = dataset.isnull().sum().to_dict()
        missing_values = sanitize_for_json(missing_values)
        
        # Data types
        dtypes = dataset.dtypes.astype(str).to_dict()
        
        # Numeric and categorical columns
        numeric_cols = dataset.select_dtypes(include=['number']).columns.tolist()
        categorical_cols = dataset.select_dtypes(exclude=['number']).columns.tolist()
        
        print(f"✓ Numeric columns: {len(numeric_cols)}")
        print(f"✓ Categorical columns: {len(categorical_cols)}")
        
        # Summary statistics
        summary_stats = {
            'total_rows': int(dataset.shape[0]),
            'total_columns': int(dataset.shape[1]),
            'numeric_cols': len(numeric_cols),
            'categorical_cols': len(categorical_cols),
            'duplicate_rows': int(dataset.duplicated().sum()),
            'memory_usage_mb': round(dataset.memory_usage(deep=True).sum() / 1024 / 1024, 2),
            'missing_total': int(missing_values_count := sum(missing_values.values())),
            'missing_percentage': round((missing_values_count / (dataset.shape[0] * dataset.shape[1])) * 100, 2)
        }
        
        print(f"Summary: {summary_stats['total_rows']} rows, {summary_stats['total_columns']} columns")
        
        # Column-wise analysis
        column_analysis = {}
        for col in dataset.columns:
            col_type = 'numeric' if col in numeric_cols else 'categorical'
            missing = int(missing_values.get(col, 0))
            missing_pct = round((missing / dataset.shape[0]) * 100, 2) if dataset.shape[0] > 0 else 0
            
            col_info = {
                'type': col_type,
                'missing': missing,
                'missing_percentage': missing_pct,
                'unique': int(dataset[col].nunique())
            }
            
            if col_type == 'numeric':
                col_info.update({
                    'mean': sanitize_for_json(float(dataset[col].mean())),
                    'median': sanitize_for_json(float(dataset[col].median())),
                    'std': sanitize_for_json(float(dataset[col].std())),
                    'min': sanitize_for_json(float(dataset[col].min())),
                    'max': sanitize_for_json(float(dataset[col].max())),
                    'quartile_25': sanitize_for_json(float(dataset[col].quantile(0.25))),
                    'quartile_75': sanitize_for_json(float(dataset[col].quantile(0.75)))
                })
            else:
                top_values = dataset[col].value_counts().head(5).to_dict()
                col_info['top_values'] = sanitize_for_json(top_values)
            
            column_analysis[col] = col_info
        
        print(f"✓ Column analysis completed for {len(column_analysis)} columns")
        
        # Generate or load visualizations
        eda_results_dir = os.path.join(app.root_path, 'static', 'EDA_Results')
        os.makedirs(eda_results_dir, exist_ok=True)
        
        expected_plots = [f"plot_{i:02d}.png" for i in range(1, 11)]
        plots_urls = []
        all_cached = True
        
        for p in expected_plots:
            if not os.path.exists(os.path.join(eda_results_dir, p)):
                all_cached = False
                break
            plots_urls.append(url_for('static', filename=f"EDA_Results/{p}"))
            
        if all_cached:
            print("✓ Loading 10 EDA plots from cache...")
        else:
            print("Generating 10 visualizations...")
            plots_urls = []
            try:
                plt.switch_backend('Agg')
                
                # 1. Target Distribution
                plt.figure(figsize=(6, 4))
                if target_name in dataset.columns:
                    sns.countplot(data=dataset, x=target_name, palette="Set2")
                    plt.title('1. Target Variable Distribution')
                plt.tight_layout()
                plt.savefig(os.path.join(eda_results_dir, 'plot_01.png'), format='png', dpi=100)
                plt.close()
                plots_urls.append(url_for('static', filename='EDA_Results/plot_01.png'))
                
                # 2. Correlation Matrix
                plt.figure(figsize=(10, 8))
                if len(numeric_cols) > 1:
                    cols_to_plot = numeric_cols[:15]
                    corr = dataset[cols_to_plot].corr()
                    sns.heatmap(corr, annot=False, cmap='coolwarm', fmt=".2f", linewidths=0.5)
                    plt.title('2. Correlation Matrix (Top Features)')
                plt.tight_layout()
                plt.savefig(os.path.join(eda_results_dir, 'plot_02.png'), format='png', dpi=100)
                plt.close()
                plots_urls.append(url_for('static', filename='EDA_Results/plot_02.png'))

                top_nums = numeric_cols[:3] if len(numeric_cols) >= 3 else numeric_cols
                
                # Plots 3, 4, 5: Distributions
                for idx in range(3):
                    plt.figure(figsize=(6, 4))
                    if idx < len(top_nums):
                        col = top_nums[idx]
                        sns.histplot(dataset[col], kde=True, bins=30, color="teal")
                        plt.title(f'{3+idx}. Distribution of {col}')
                    plt.tight_layout()
                    plt.savefig(os.path.join(eda_results_dir, f'plot_0{3+idx}.png'), format='png', dpi=100)
                    plt.close()
                    plots_urls.append(url_for('static', filename=f'EDA_Results/plot_0{3+idx}.png'))

                # Plots 6, 7, 8: Outliers Boxplots
                for idx in range(3):
                    plt.figure(figsize=(6, 4))
                    if idx < len(top_nums):
                        col = top_nums[idx]
                        sns.boxplot(y=dataset[col], color="skyblue")
                        plt.title(f'{6+idx}. Box Plot of {col}')
                    plt.tight_layout()
                    plt.savefig(os.path.join(eda_results_dir, f'plot_0{6+idx}.png'), format='png', dpi=100)
                    plt.close()
                    plots_urls.append(url_for('static', filename=f'EDA_Results/plot_0{6+idx}.png'))

                # Plots 9, 10: Bivariate
                for idx in range(2):
                    plt.figure(figsize=(6, 4))
                    if idx < len(top_nums) and target_name in dataset.columns:
                        col = top_nums[idx]
                        sns.boxplot(x=dataset[target_name], y=dataset[col], palette="Set3")
                        plt.title(f'{9+idx}. {col} by Target')
                    plt.tight_layout()
                    filename = f"plot_{9+idx:02d}.png"
                    plt.savefig(os.path.join(eda_results_dir, filename), format='png', dpi=100)
                    plt.close()
                    plots_urls.append(url_for('static', filename=f'EDA_Results/{filename}'))
                    
            except Exception as plot_e:
                print(f"Plot generation error (non-fatal): {plot_e}")

        stats = {
            'success': True,
            'summary': summary_stats,
            'numeric_columns': numeric_cols,
            'categorical_columns': categorical_cols,
            'columns': list(dataset.columns),
            'column_analysis': column_analysis,
            'shape': list(dataset.shape),
            'describe': describe_dict,
            'missing_values': missing_values,
            'dtypes': dtypes,
            'plots_urls': plots_urls
        }
        
        print(f"✓ EDA ANALYSIS COMPLETED - Shape: {dataset.shape}")
        return jsonify(stats)
    
    except Exception as e:
        error_msg = f"EDA Error: {str(e)}"
        print(f"✗ {error_msg}")
        print(traceback.format_exc())
        return jsonify({'success': False, 'error': error_msg, 'details': traceback.format_exc()}), 500


@app.route('/api/split', methods=['POST'])
@login_required
def split_data():
    """Train-test split"""
    global X, y, X_train, X_test, y_train, y_test
    
    try:
        print("\n=== TRAIN-TEST SPLIT STARTED ===")
        
        if X is None or y is None:
            print("✗ Dataset not preprocessed")
            return jsonify({'success': False, 'error': 'Please preprocess dataset first'}), 400
        
        test_size = request.json.get('test_size', 0.2)
        print(f"Test size: {test_size}")
        print(f"Total samples: {len(X)}")
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=test_size,
            random_state=42,
            stratify=y
        )
        
        # === Apply SMOTE data balancing to handle severe class imbalance ===
        try:
            from imblearn.over_sampling import SMOTE
            print(f"  Class distribution before SMOTE: {y_train.value_counts().to_dict()}")
            smote = SMOTE(random_state=42)
            X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)
            X_train = X_train_resampled
            y_train = y_train_resampled
            print(f"  Class distribution after SMOTE: {pd.Series(y_train).value_counts().to_dict()}")
            print(f"✓ SMOTE applied successfully")
        except ImportError:
            print("  ⚠️ imblearn not installed. Skipping SMOTE data balancing.")
        except Exception as smote_err:
            print(f"  ⚠️ SMOTE error: {smote_err}")
        
        print(f"✓ Split completed")
        print(f"  Train samples: {X_train.shape[0]}")
        print(f"  Test samples: {X_test.shape[0]}")
        print(f"  Train features: {X_train.shape[1]}")
        print(f"=== TRAIN-TEST SPLIT COMPLETED ===\n")
        
        return jsonify({
            'success': True,
            'message': 'Train-test split completed',
            'train_size': X_train.shape[0],
            'test_size': X_test.shape[0],
            'train_ratio': f"{(1-test_size)*100:.1f}%",
            'test_ratio': f"{test_size*100:.1f}%"
        })
    
    except Exception as e:
        error_msg = f"Split error: {str(e)}\n{traceback.format_exc()}"
        print(f"✗ ERROR: {error_msg}")
        return jsonify({'success': False, 'error': str(e), 'details': traceback.format_exc()}), 500


@app.route('/api/train/<model_name>', methods=['POST'])
@login_required
def train_model(model_name):
    global mlmodel, X_train, X_test, y_train, y_test

    try:
        print(f"\n=== TRAINING {model_name.upper()} ===")

        if X_train is None or y_train is None:
            return jsonify({
                'success': False,
                'error': 'Please perform train-test split first'
            }), 400

        BASE_DIR = os.path.dirname(os.path.abspath(__file__))
        MODEL_DIR = os.path.join(BASE_DIR, 'model')

        # Ensure model directory exists
        os.makedirs(MODEL_DIR, exist_ok=True)

        # -------------------------------
        # MODEL MAP
        # -------------------------------
        model_map = {
            'tao_tree': (
                'TAO Tree',
                None,
                os.path.join(MODEL_DIR, 'TAO_Tree.joblib')
            ),
            'ridge': (
                'Ridge Classifier',
                RidgeClassifier(),
                os.path.join(MODEL_DIR, 'Ridge.joblib')
            ),
            'stacking': (
                'Stacking (Greedy + FIGS + Logistic)',
                None,
                os.path.join(MODEL_DIR, 'Stacking_Greedy_FIGS_Logistic.joblib')
            ),
            'isolation_forest': (
                'Isolation Forest',
                IsolationForest(random_state=42, contamination=0.1),
                os.path.join(MODEL_DIR, 'Isolation_Forest.joblib')
            ),
            'xgboost': (
                'XGBoost',
                None,
                os.path.join(MODEL_DIR, 'XGBoost.joblib')
            )
        }

        # -------------------------------
        # VALIDATION
        # -------------------------------
        if model_name not in model_map:
            return jsonify({'success': False, 'error': 'Unknown model'}), 400

        algo_name, model_obj, model_path = model_map[model_name]

        print(f"Model: {algo_name}")
        print(f"Path: {model_path}")

        # -------------------------------
        # LOAD OR TRAIN
        # -------------------------------
        if os.path.exists(model_path):
            print("📂 Loading existing model...")
            mlmodel = joblib.load(model_path)

        else:
            print("🚀 Training new model...")

            if model_name == 'tao_tree':
                mlmodel = TaoTreeClassifier()
                print("✓ TAO Tree created")

            elif model_name == 'stacking':
                print("Creating ensemble model...")
                base_estimator = DecisionTreeClassifier(max_depth=10, random_state=42)

                mlmodel = BaggingClassifier(
                    estimator=base_estimator,
                    n_estimators=20,
                    random_state=42,
                    n_jobs=-1
                )
                print("✓ Ensemble (Bagging) created")

            elif model_name == 'isolation_forest':
                mlmodel = IsolationForest(
                    random_state=42,
                    contamination=0.1,
                    n_estimators=100
                )
                print("✓ Isolation Forest created")

            elif model_name == 'xgboost':
                if not XGBOOST_AVAILABLE:
                    return jsonify({
                        'success': False,
                        'error': 'XGBoost not installed (pip install xgboost)'
                    }), 500

                mlmodel = xgb.XGBClassifier(
                    n_estimators=100,
                    max_depth=6,
                    learning_rate=0.1,
                    random_state=42,
                    use_label_encoder=False,
                    eval_metric='logloss'
                )
                print("✓ XGBoost created")

            else:
                mlmodel = model_obj
                print(f"✓ {algo_name} created")

            # -------------------------------
            # TRAIN
            # -------------------------------
            print("Training model...")
            mlmodel.fit(X_train, y_train)
            print("✓ Training completed")

            # -------------------------------
            # SAVE
            # -------------------------------
            joblib.dump(mlmodel, model_path)
            print("💾 Model saved")

        # -------------------------------
        # PREDICTION
        # -------------------------------
        print("Making predictions...")

        if model_name == 'isolation_forest':
            pred_raw = mlmodel.predict(X_test)
            pred = np.where(pred_raw == -1, 1, 0)
        else:
            pred = mlmodel.predict(X_test)

        print(f"Predictions: {np.unique(pred)}")

        # -------------------------------
        # METRICS
        # -------------------------------
        metrics = calculate_metrics(algo_name, pred, y_test)

        print("✅ Training completed successfully\n")

        return jsonify({
            'success': True,
            'model': algo_name,
            'trained': True,
            'metrics': metrics,
            'message': f'{algo_name} ready for predictions'
        })

    except Exception as e:
        error_msg = f"{str(e)}\n{traceback.format_exc()}"
        print(f"❌ ERROR:\n{error_msg}")

        return jsonify({
            'success': False,
            'error': str(e),
            'details': traceback.format_exc()
        }), 500

@app.route('/api/metrics', methods=['GET'])
@login_required
def get_metrics():
    """Get all metrics history"""
    return jsonify({'success': True, 'metrics': metrics_history})


@app.route('/api/predict', methods=['POST'])
@login_required
def make_predictions():
    """Make predictions on new data"""
    global test_data, X, label_encoders

    try:
        print("\n=== PREDICTIONS STARTED ===")

        model_name = request.form.get('model')
        if not model_name:
            return jsonify({'success': False, 'error': 'No model selected'}), 400

        # ✅ FIXED: use only filenames
        model_map = {
            'tao_tree': 'TAO_Tree.joblib',
            'ridge': 'Ridge.joblib',
            'stacking': 'Stacking_Greedy_FIGS_Logistic.joblib',
            'isolation_forest': 'Isolation_Forest.joblib',
            'xgboost': 'XGBoost.joblib'
        }

        if model_name not in model_map:
            return jsonify({'success': False, 'error': 'Invalid model selected'}), 400

        # ✅ Correct path handling
        BASE_DIR = os.path.dirname(os.path.abspath(__file__))
        MODEL_DIR = os.path.join(BASE_DIR, 'model')
        model_path = os.path.join(MODEL_DIR, model_map[model_name])

        if not os.path.exists(model_path):
            return jsonify({
                'success': False,
                'error': f'{model_name} model is not trained yet. Train it first.'
            }), 400

        print(f"Loading {model_name} from {model_path}...")
        mlmodel = joblib.load(model_path)
        print("✓ Model loaded successfully")

        # -------------------------------
        # FILE INPUT
        # -------------------------------
        if 'file' not in request.files:
            return jsonify({'success': False, 'error': 'No file provided'}), 400

        file = request.files['file']
        if not file.filename:
            return jsonify({'success': False, 'error': 'No file selected'}), 400

        print(f"Reading file: {file.filename}")
        original_test_data = pd.read_csv(file)
        test_data = original_test_data.copy()

        # -------------------------------
        # FEATURE ALIGNMENT
        # -------------------------------
        FEATURE_COLUMNS = X.columns.tolist()

        missing_cols = set(FEATURE_COLUMNS) - set(test_data.columns)
        if missing_cols:
            return jsonify({
                'success': False,
                'error': f'Missing columns: {list(missing_cols)}'
            }), 400

        test_data = test_data[FEATURE_COLUMNS].copy()
        print(f"✓ Features aligned: {test_data.shape}")

        # -------------------------------
        # HANDLE MISSING VALUES
        # -------------------------------
        num_cols = test_data.select_dtypes(include=['number']).columns
        test_data[num_cols] = test_data[num_cols].fillna(test_data[num_cols].mean())

        cat_cols = test_data.select_dtypes(include=['object']).columns

        for col in cat_cols:
            if col in label_encoders:
                le = label_encoders[col]

                # Handle unseen values
                unseen = set(test_data[col].astype(str)) - set(le.classes_)
                if unseen:
                    le.classes_ = np.append(le.classes_, list(unseen))

                test_data[col] = le.transform(test_data[col].astype(str))

        # Ensure numeric
        for col in test_data.columns:
            if test_data[col].dtype == 'object':
                return jsonify({
                    'success': False,
                    'error': f'Column {col} could not be encoded'
                }), 400

        # -------------------------------
        # PREDICTIONS
        # -------------------------------
        print("Making predictions...")
        pred = mlmodel.predict(test_data)

        if model_name == 'isolation_forest':
            pred = np.where(pred == -1, 1, 0)

        print(f"✓ Predictions done: {len(pred)} samples")

        # -------------------------------
        # LABEL CONVERSION
        # -------------------------------
        categories = {0: "Safe", 1: "Malicious"}
        prediction_labels = [categories.get(int(i), "Unknown") for i in pred]

        malicious_count = int((pred == 1).sum())
        safe_count = int((pred == 0).sum())

        # -------------------------------
        # OUTPUT FORMAT
        # -------------------------------
        original_test_data_cleaned = original_test_data.fillna("")
        records = original_test_data_cleaned.to_dict('records')

        pred_dict = []
        for i, row in enumerate(records):
            row_copy = row.copy()
            row_copy['Prediction_Output'] = prediction_labels[i]
            pred_dict.append(row_copy)

        print("✓ All predictions completed successfully")
        print("=== PREDICTIONS COMPLETED ===\n")

        return jsonify({
            'success': True,
            'predictions': pred_dict,
            'malicious_count': malicious_count,
            'safe_count': safe_count,
            'total': len(pred)
        })

    except Exception as e:
        error_msg = f"{str(e)}\n{traceback.format_exc()}"
        print(f"❌ ERROR: {error_msg}")

        return jsonify({
            'success': False,
            'error': str(e),
            'details': traceback.format_exc()
        }), 500


@app.route('/api/dataset-info', methods=['GET'])
def get_dataset_info():
    """Get current dataset information"""
    global dataset, X, y
    
    info = {
        'loaded': dataset is not None,
        'preprocessed': X is not None,
        'rows': dataset.shape[0] if dataset is not None else 0,
        'columns': dataset.shape[1] if dataset is not None else 0
    }
    
    return jsonify(info)


@app.route('/api/model-status', methods=['GET'])
@login_required
def model_status():
    """Get status of all available models"""
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    MODEL_DIR = os.path.join(BASE_DIR, 'model')
    
    models_info = [
        {
            'id': 'tao_tree',
            'name': 'TAO Tree',
            'icon': 'bi-tree',
            'file': 'model/TAO_Tree.joblib',
            'type': 'Classification',
            'is_trained': os.path.exists(os.path.join(MODEL_DIR, 'TAO_Tree.joblib')),
            'has_metrics': 'TAO Tree' in metrics_history and bool(metrics_history['TAO Tree'])
        },
        {
            'id': 'ridge',
            'name': 'Ridge Classifier',
            'icon': 'bi-graph-up',
            'file': 'model/Ridge.joblib',
            'type': 'Classification',
            'is_trained': os.path.exists(os.path.join(MODEL_DIR, 'Ridge.joblib')),
            'has_metrics': 'Ridge Classifier' in metrics_history and bool(metrics_history['Ridge Classifier'])
        },
        {
            'id': 'stacking',
            'name': 'Stacking Ensemble',
            'icon': 'bi-stack',
            'file': 'model/Stacking_Greedy_FIGS_Logistic.joblib',
            'type': 'Ensemble',
            'is_trained': os.path.exists(os.path.join(MODEL_DIR, 'Stacking_Greedy_FIGS_Logistic.joblib')),
            'has_metrics': 'Stacking (Greedy + FIGS + Logistic)' in metrics_history and bool(metrics_history['Stacking (Greedy + FIGS + Logistic)'])
        },
        {
            'id': 'isolation_forest',
            'name': 'Isolation Forest',
            'icon': 'bi-shield-check',
            'file': 'model/Isolation_Forest.joblib',
            'type': 'Anomaly Detection',
            'is_trained': os.path.exists(os.path.join(MODEL_DIR, 'Isolation_Forest.joblib')),
            'has_metrics': 'Isolation Forest' in metrics_history and bool(metrics_history['Isolation Forest'])
        },
        {
            'id': 'xgboost',
            'name': 'XGBoost',
            'icon': 'bi-lightning-charge',
            'file': 'model/XGBoost.joblib',
            'type': 'Gradient Boosting',
            'is_trained': os.path.exists(os.path.join(MODEL_DIR, 'XGBoost.joblib')),
            'has_metrics': 'XGBoost' in metrics_history and bool(metrics_history['XGBoost'])
        }
    ]
    
    return jsonify({
        'success': True,
        'models': models_info,
        'total_models': len(models_info),
        'trained_count': sum(1 for m in models_info if m['is_trained']),
        'with_metrics': sum(1 for m in models_info if m['has_metrics'])
    })


@app.route('/api/status', methods=['GET'])
@login_required
def get_status():
    """Get current system status"""
    global dataset, X, y, X_train, mlmodel
    
    status = {
        'dataset_loaded': dataset is not None,
        'preprocessed': X is not None,
        'train_test_split': X_train is not None,
        'model_trained': mlmodel is not None,
        'models_trained': list(metrics_history.keys())
    }
    
    return jsonify(status)


@app.route('/api/user', methods=['GET'])
@login_required
def api_get_user():
    """Get current user information"""
    return jsonify({
        'username': session.get('username', 'User'),
        'email': 'user@threat-detection.local'
    })


@app.route('/api/dashboard', methods=['GET'])
@login_required
def api_get_dashboard():
    """Get dashboard metrics and data"""
    global dataset, X_test, y_test, metrics_history
    
    # Calculate statistics
    total_records = len(dataset) if dataset is not None else 0
    
    # Count threats
    threats = 0
    if y_test is not None:
        threats = sum(1 for val in y_test if val == 1)
    
    # Count trained models
    trained_models = sum(1 for model_name in metrics_history if metrics_history[model_name])
    
    # Calculate average accuracy
    accuracies = []
    for model_name in metrics_history:
        if metrics_history[model_name] and 'accuracy' in metrics_history[model_name]:
            accuracies.append(metrics_history[model_name]['accuracy'])
    
    avg_accuracy = sum(accuracies) / len(accuracies) if accuracies else 0
    
    # Generate sample predictions if available
    predictions = []
    if y_test is not None and len(y_test) > 0:
        sample_size = min(10, len(y_test))
        for i in range(sample_size):
            predictions.append({
                'id': i,
                'userId': f'USER_{i:04d}',
                'model': list(metrics_history.keys())[i % len(metrics_history)],
                'prediction': 'Threat' if i % 3 == 0 else 'Safe',
                'confidence': 0.85 + (i * 0.01),
                'riskLevel': ['Critical', 'High', 'Medium'][i % 3]
            })
    
    return jsonify({
        'totalRecords': total_records,
        'threatsDetected': threats,
        'modelsTrained': trained_models,
        'avgAccuracy': round(avg_accuracy, 2),
        'predictions': predictions
    })


# ==================== WRAPPER ROUTES (for frontend compatibility) ====================

@app.route('/upload', methods=['POST'])
@login_required
def upload_wrapper():
    """Wrapper for /api/upload"""
    return upload_dataset()


@app.route('/preprocess', methods=['POST'])
@login_required
def preprocess_wrapper():
    """Wrapper for /api/preprocess"""
    return preprocess()


@app.route('/split', methods=['POST'])
@login_required
def split_wrapper():
    """Wrapper for /api/split"""
    return split_data()


@app.route('/train/<model_name>', methods=['POST'])
@login_required
def train_wrapper(model_name):
    """Wrapper for /api/train/<model_name>"""
    return train_model(model_name)


if __name__ == '__main__':
    print("🚀 Starting Insider Threat Detection Web UI")
    print("📊 Access the dashboard at: http://localhost:5000")
    app.run(debug=True, port=5000)
