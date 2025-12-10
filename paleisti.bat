@echo off
TITLE ElektrosGidas AI

cd /d "%~dp0"

if not exist "app.py" (
    echo KLAIDA: Nerastas failas 'app.py'!
    echo Isitikinkite, kad sis .bat failas yra tame paciame aplanke kaip app.py.
    pause
    exit
)

echo Paleidziama narsykle...
python -m streamlit run app.py

if %errorlevel% neq 0 (

    echo IVYKO KLAIDA. Perskaitykite zinute auksciau.

    pause
)