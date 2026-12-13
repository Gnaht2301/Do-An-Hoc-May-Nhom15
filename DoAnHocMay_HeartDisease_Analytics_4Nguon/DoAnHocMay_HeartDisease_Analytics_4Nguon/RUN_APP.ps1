$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot

Write-Host '=== HEART DISEASE ANALYTICS - 4 NGUON ===' -ForegroundColor Cyan

if (-not (Test-Path '.\.venv\Scripts\python.exe')) {
    py -m venv .venv
}

. .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements_full_data.txt

Write-Host 'Dang huan luyen mo hinh nhi phan tren 4 nguon...' -ForegroundColor Yellow
python train_full_data.py

Write-Host 'Dang chay thu nghiem nhan goc 0-4 tren 3 nguon co du nhan...' -ForegroundColor Yellow
python train_multiclass_experiment.py

Write-Host 'Dang khoi dong Streamlit...' -ForegroundColor Green
streamlit run app.py
