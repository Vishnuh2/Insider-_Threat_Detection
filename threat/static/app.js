// Global variables
let chartsMap = {};

// ==================== Utilities ====================

function showAlert(message, type = 'info', details = null) {
    let alertHTML = `
        <div class="alert alert-${type} alert-dismissible fade show" role="alert">
            <i class="bi bi-${type === 'success' ? 'check-circle' : type === 'danger' ? 'exclamation-circle' : 'info-circle'}"></i>
            <strong>${message}</strong>
    `;
    
    if (details) {
        alertHTML += `
            <br>
            <small class="text-muted" style="display: block; margin-top: 5px;">
                <code>${details}</code>
            </small>
        `;
    }
    
    alertHTML += `
            <button type="button" class="btn-close" data-bs-dismiss="alert"></button>
        </div>
    `;
    
    $('#alertContainer').prepend(alertHTML);
    setTimeout(() => $('.alert').fadeOut(() => $('.alert').remove()), 6000);
    
    // Also log to console
    console.log(`[${type.toUpperCase()}] ${message}`, details);
}

function showLoading() {
    $('#loadingSpinner').removeClass('d-none');
}

function hideLoading() {
    $('#loadingSpinner').addClass('d-none');
}

function updateModelStatus() {
    $.get('/api/model-status', function(data) {
        const modelStatusDiv = $('#modelStatus');
        const banner = $('#modelsWorkingBanner');
        const bannerText = $('#modelsWorkingText');
        
        if (!data.success) return;
        
        let html = '';
        data.models.forEach(model => {
            const trained = model.is_trained ? 'success' : 'secondary';
            const status = model.is_trained ? '✓ Working' : '○ Not Trained';
            const metrics = model.has_metrics ? '<span class="badge bg-info ms-2">Metrics ✓</span>' : '';
            const typeColor = model.type === 'Anomaly Detection' ? 'danger' : 
                            model.type === 'Gradient Boosting' ? 'warning' :
                            model.type === 'Ensemble' ? 'primary' : 'secondary';
            
            html += `
                <div class="col-md-6 col-lg-4 mb-3">
                    <div class="card border-${trained}">
                        <div class="card-body">
                            <h6 class="card-title">
                                <i class="bi ${model.icon}"></i> ${model.name}
                            </h6>
                            <p class="mb-2">
                                <span class="badge bg-${trained}">${status}</span>
                                <span class="badge bg-${typeColor}">${model.type}</span>
                                ${metrics}
                            </p>
                            <small class="text-muted">
                                ${model.is_trained ? '✓ Ready for predictions' : 'Train this model'}
                            </small>
                        </div>
                    </div>
                </div>
            `;
        });
        
        if (data.trained_count > 0) {
            html += `
                <div class="col-12 mt-2">
                    <p class="text-muted"><strong>${data.trained_count}/${data.total_models}</strong> models working | <strong>${data.with_metrics}</strong> with metrics</p>
                </div>
            `;
            
            // Show banner with working models info
            let modelList = data.models.filter(m => m.is_trained).map(m => `<strong>${m.name}</strong>`).join(', ');
            bannerText.html(`${data.trained_count} model(s) successfully trained and working: ${modelList}`);
            banner.show();
        } else {
            banner.hide();
        }
        
        modelStatusDiv.html(html);
    });
}

function updateStatus() {
    $.get('/api/status', function(data) {
        const statusPanel = $('#statusPanel');
        statusPanel.html(`
            <p class="mb-1"><strong>Dataset:</strong> 
                <span class="badge ${data.dataset_loaded ? 'bg-success' : 'bg-danger'}">
                    ${data.dataset_loaded ? 'Loaded' : 'Not Loaded'}
                </span>
            </p>
            <p class="mb-1"><strong>Preprocessed:</strong> 
                <span class="badge ${data.preprocessed ? 'bg-success' : 'bg-danger'}">
                    ${data.preprocessed ? 'Yes' : 'No'}
                </span>
            </p>
            <p class="mb-1"><strong>Split:</strong> 
                <span class="badge ${data.train_test_split ? 'bg-success' : 'bg-danger'}">
                    ${data.train_test_split ? 'Done' : 'Pending'}
                </span>
            </p>
            <p class="mb-1"><strong>Model:</strong> 
                <span class="badge ${data.model_trained ? 'bg-success' : 'bg-danger'}">
                    ${data.model_trained ? 'Trained' : 'Not Trained'}
                </span>
            </p>
        `);
        
        // Enable/disable buttons based on status
        $('#preprocessBtn').prop('disabled', !data.dataset_loaded);
        $('#splitBtn').prop('disabled', !data.preprocessed);
        $('.model-btn').prop('disabled', !data.train_test_split);
        $('#edaBtn').prop('disabled', !data.preprocessed);
        $('#predictBtn').prop('disabled', !data.model_trained);
        $('#runPredictionBtn').prop('disabled', !data.model_trained);
        
        // Update model status display
        updateModelStatus();
    });
}

// ==================== Dataset Upload ====================

$('#datasetInput').on('change', function() {
    if (this.files.length === 0) return;
    
    showLoading();
    const formData = new FormData();
    formData.append('file', this.files[0]);
    
    $.ajax({
        url: '/api/upload',
        type: 'POST',
        data: formData,
        processData: false,
        contentType: false,
        success: function(data) {
            hideLoading();
            showAlert(`Dataset loaded successfully! ${data.shape[0]} rows, ${data.shape[1]} columns`, 'success');
            
            // Show preview
            let preview = '<table class="table table-sm"><thead><tr>';
            data.columns.forEach(col => preview += `<th>${col}</th>`);
            preview += '</tr></thead><tbody>';
            data.head.forEach(row => {
                preview += '<tr>';
                data.columns.forEach(col => preview += `<td>${row[col]}</td>`);
                preview += '</tr>';
            });
            preview += '</tbody></table>';
            $('#dataPreview').html(preview);
            
            // Show stats
            $('#datasetStats').html(`
                <p class="mb-1"><strong>Rows:</strong> ${data.shape[0]}</p>
                <p class="mb-1"><strong>Columns:</strong> ${data.shape[1]}</p>
                <p class="mb-0"><strong>File:</strong> ${this.files[0].name}</p>
            `.bind(this));
            
            updateStatus();
        },
        error: function(err) {
            hideLoading();
            let errorMsg = 'Failed to upload dataset';
            let errorDetails = null;
            
            if (err.responseJSON) {
                errorMsg = err.responseJSON.error || errorMsg;
                errorDetails = err.responseJSON.details || null;
            }
            
            showAlert(errorMsg, 'danger', errorDetails);
        }
    });
});

// ==================== Preprocessing ====================

$('#preprocessBtn').on('click', function() {
    showLoading();
    
    $.ajax({
        url: '/api/preprocess',
        type: 'POST',
        success: function(data) {
            hideLoading();
            showAlert('Data preprocessing completed!', 'success');
            
            // Show preprocessing info
            $('#datasetStats').html(`
                <p class="mb-1"><strong>Features:</strong> ${data.features}</p>
                <p class="mb-1"><strong>Samples:</strong> ${data.samples}</p>
                <p class="mb-1"><strong>Classes:</strong> ${Object.keys(data.class_distribution).join(', ')}</p>
            `);
            
            updateStatus();
        },
        error: function(err) {
            hideLoading();
            let errorMsg = 'Preprocessing failed';
            let errorDetails = null;
            
            if (err.responseJSON) {
                errorMsg = err.responseJSON.error || errorMsg;
                errorDetails = err.responseJSON.details || null;
            }
            
            showAlert(errorMsg, 'danger', errorDetails);
        }
    });
});

// ==================== Train/Test Split ====================

$('#splitBtn').on('click', function() {
    showLoading();
    const testSize = parseInt($('#testSizeInput').val()) / 100;
    
    $.ajax({
        url: '/api/split',
        type: 'POST',
        contentType: 'application/json',
        data: JSON.stringify({ test_size: testSize }),
        success: function(data) {
            hideLoading();
            showAlert('Train-test split completed!', 'success');
            
            $('#trainingProgress').html(`
                <div class="metrics-grid">
                    <div class="metric-box">
                        <div class="metric-label">Training Samples</div>
                        <div class="metric-value">${data.train_size}</div>
                    </div>
                    <div class="metric-box">
                        <div class="metric-label">Test Samples</div>
                        <div class="metric-value">${data.test_size}</div>
                    </div>
                    <div class="metric-box">
                        <div class="metric-label">Train %</div>
                        <div class="metric-value">${data.train_ratio}</div>
                    </div>
                    <div class="metric-box">
                        <div class="metric-label">Test %</div>
                        <div class="metric-value">${data.test_ratio}</div>
                    </div>
                </div>
            `);
            
            updateStatus();
        },
        error: function(err) {
            hideLoading();
            let errorMsg = 'Split failed';
            let errorDetails = null;
            
            if (err.responseJSON) {
                errorMsg = err.responseJSON.error || errorMsg;
                errorDetails = err.responseJSON.details || null;
            }
            
            showAlert(errorMsg, 'danger', errorDetails);
        }
    });
});

// ==================== Model Training ====================

$('.model-btn').on('click', function() {
    const modelName = $(this).data('model');
    const modelNames = {
        'tao_tree': 'TAO Tree',
        'ridge': 'Ridge Classifier',
        'stacking': 'Stacking Model'
    };
    
    const btn = $(this);
    const originalText = btn.html();
    btn.html('<span class="spinner-border spinner-border-sm me-2" role="status" aria-hidden="true"></span>Training...');
    btn.prop('disabled', true);
    
    $.ajax({
        url: `/api/train/${modelName}`,
        type: 'POST',
        success: function(data) {
            hideLoading();
            btn.html(originalText);
            btn.prop('disabled', false);
            
            // Enhanced success message with working confirmation
            showAlert(`✓ ${data.model} is working and trained successfully!`, 'success');
            
            // Display metrics
            displayMetrics();
            updateStatus();
        },
        error: function(err) {
            hideLoading();
            btn.html(originalText);
            btn.prop('disabled', false);
            
            let errorMsg = 'Training failed';
            let errorDetails = null;
            
            if (err.responseJSON) {
                errorMsg = err.responseJSON.error || errorMsg;
                errorDetails = err.responseJSON.details || null;
            }
            
            showAlert(`✗ ${modelName} training failed: ${errorMsg}`, 'danger', errorDetails);
        }
    });
});

function displayMetrics() {
    $.get('/api/metrics', function(data) {
        let metricsHTML = '<div class="row">';
        
        for (const [modelName, metrics] of Object.entries(data.metrics)) {
            if (Object.keys(metrics).length === 0) continue;
            
            metricsHTML += `
                <div class="col-md-6 mb-3">
                    <div class="card">
                        <div class="card-header">
                            <h6 class="mb-0">${modelName}</h6>
                        </div>
                        <div class="card-body">
                            <div class="metrics-grid">
                                <div class="metric-box">
                                    <div class="metric-label">Accuracy</div>
                                    <div class="metric-value">${metrics.accuracy}%</div>
                                </div>
                                <div class="metric-box">
                                    <div class="metric-label">Precision</div>
                                    <div class="metric-value">${metrics.precision}%</div>
                                </div>
                                <div class="metric-box">
                                    <div class="metric-label">Recall</div>
                                    <div class="metric-value">${metrics.recall}%</div>
                                </div>
                                <div class="metric-box">
                                    <div class="metric-label">F1-Score</div>
                                    <div class="metric-value">${metrics.f1_score}%</div>
                                </div>
                            </div>
                            <p class="text-muted small mt-2">Updated: ${metrics.timestamp}</p>
                        </div>
                    </div>
                </div>
            `;
        }
        
        metricsHTML += '</div>';
        $('#metricsComparison').html(metricsHTML);
        $('#modelMetrics').html(createModelComparisonTable(data.metrics));
    });
}

function createModelComparisonTable(metrics) {
    let html = '<div class="table-responsive"><table class="table table-hover"><thead><tr>';
    html += '<th>Model</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1-Score</th><th>Status</th></tr></thead><tbody>';
    
    for (const [modelName, m] of Object.entries(metrics)) {
        if (Object.keys(m).length === 0) continue;
        html += `
            <tr>
                <td><strong>${modelName}</strong></td>
                <td>${m.accuracy}%</td>
                <td>${m.precision}%</td>
                <td>${m.recall}%</td>
                <td>${m.f1_score}%</td>
                <td><span class="badge bg-success">Trained</span></td>
            </tr>
        `;
    }
    
    html += '</tbody></table></div>';
    return html;
}

// ==================== EDA ====================

$('#edaBtn').on('click', function() {
    window.open('/eda', '_blank');
});

// ==================== Predictions ====================

$('#predictBtn').on('click', function() {
    const triggerEl = document.querySelector('#predictions-tab');
    bootstrap.Tab.getInstance(triggerEl)?.show() || new bootstrap.Tab(triggerEl).show();
});

$('#runPredictionBtn').on('click', function() {
    const fileInput = $('#predictionInput');
    const selectedModel = $('#modelSelect').val();
    
    if (fileInput[0].files.length === 0) {
        showAlert('Please select a file', 'warning');
        return;
    }
    
    if (!selectedModel) {
        showAlert('Please select a model to run predictions with', 'warning');
        return;
    }
    
    showLoading();
    const formData = new FormData();
    formData.append('file', fileInput[0].files[0]);
    formData.append('model', selectedModel);
    
    $.ajax({
        url: '/api/predict',
        type: 'POST',
        data: formData,
        processData: false,
        contentType: false,
        success: function(data) {
            hideLoading();
            showAlert(`Predictions completed successfully using ${$('#modelSelect option:selected').text()}!`, 'success');
            
            let predHTML = `
                <div class="metrics-grid">
                    <div class="metric-box">
                        <div class="metric-label">Total Records</div>
                        <div class="metric-value">${data.total}</div>
                    </div>
                    <div class="metric-box">
                        <div class="metric-label">Malicious</div>
                        <div class="metric-value" style="color: #ef4444;">${data.malicious_count}</div>
                    </div>
                    <div class="metric-box">
                        <div class="metric-label">Safe</div>
                        <div class="metric-value" style="color: #10b981;">${data.safe_count}</div>
                    </div>
                </div>
            `;
            
            if (data.predictions && data.predictions.length > 0) {
                const firstRow = data.predictions[0];
                const featureColumns = Object.keys(firstRow).filter(k => k !== 'Prediction_Output');
                
                predHTML += '<div class="table-responsive mt-3"><table class="table table-sm table-striped"><thead><tr>';
                predHTML += '<th>#</th>';
                featureColumns.forEach(col => {
                    predHTML += `<th>${col}</th>`;
                });
                predHTML += '<th>Prediction Output</th></tr></thead><tbody>';
                
                // Show maximum first 100 rows to prevent extreme DOM lag, or show all if it's small
                const displayRows = data.predictions.slice(0, 500); 
                
                displayRows.forEach((row, idx) => {
                    predHTML += `<tr><td>${idx + 1}</td>`;
                    
                    featureColumns.forEach(col => {
                        predHTML += `<td>${row[col]}</td>`;
                    });
                    
                    const pVal = row['Prediction_Output'];
                    const badgeColor = typeof pVal === 'string' && pVal.toLowerCase() === 'malicious' ? 'danger' : (pVal === 1 ? 'danger' : 'success');
                    const readablePred = typeof pVal === 'string' && pVal.toLowerCase() === 'malicious' ? 'Malicious' : (pVal === 1 ? 'Malicious' : 'Safe');
                    predHTML += `<td><span class="badge bg-${badgeColor}">${readablePred}</span></td></tr>`;
                });
                
                if (data.predictions.length > 500) {
                    predHTML += `<tr><td colspan="${featureColumns.length + 2}" class="text-center text-muted">Showing first 500 of ${data.predictions.length} records in browser</td></tr>`;
                }
                
                predHTML += '</tbody></table></div>';
            }
            $('#predictionResults').html(predHTML);
        },
        error: function(err) {
            hideLoading();
            let errorMsg = 'Prediction failed';
            let errorDetails = null;
            
            if (err.responseJSON) {
                errorMsg = err.responseJSON.error || errorMsg;
                errorDetails = err.responseJSON.details || null;
            }
            
            showAlert(errorMsg, 'danger', errorDetails);
        }
    });
});

$('#predictionInput').on('change', function() {
    $('#runPredictionBtn').prop('disabled', false);
});

// ==================== Initialization ====================

$(document).ready(function() {
    console.log('Insider Threat Detection UI loaded');
    updateStatus();
    setInterval(updateStatus, 5000);
});
