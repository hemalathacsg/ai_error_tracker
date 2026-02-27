@echo off
echo Creating AI_Error_Tracker project structure...



REM Create files
type nul > config\config.yaml

type nul > src\__init__.py
type nul > src\step1_pptx_to_image.py
type nul > src\step2_color_detection.py
type nul > src\step3_contour_extraction.py
type nul > src\step4_cropping.py
type nul > src\step5_vlm_classification.py
type nul > src\step6_aggregation.py
type nul > src\step7_excel_output.py

type nul > src\utils\__init__.py
type nul > src\utils\file_utils.py
type nul > src\utils\image_utils.py
type nul > src\utils\validation.py

type nul > main.py
type nul > requirements.txt
type nul > README.md

echo.
echo Project structure created successfully!
echo.
pause
