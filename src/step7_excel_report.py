"""
Step 7: Excel Report Generation
Generates comprehensive error report from VLM results
"""

import sys
import json
import csv
from pathlib import Path
from datetime import datetime
from typing import Dict, List
import argparse
from loguru import logger

try:
    import openpyxl
    from openpyxl.styles import Font, Alignment, PatternFill, Border, Side
    from openpyxl.utils import get_column_letter
except ImportError:
    logger.error("openpyxl not installed. Run: pip install openpyxl")
    sys.exit(1)


# Error categories (in order)
ERROR_CATEGORIES = [
    "Title block",
    "Dittos",
    "Views",
    "Reference Wrong",
    "Dimensions Missing",
    "Dimensions Wrong",
    "Tolerances",
    "Hole Callout",
    "Surface Finish",
    "Material",
    "Heat treatment Note",
    "Flame Cut Sheet",
    "BOM",
    "Others",
    "Sheets"
]


class ExcelReportGenerator:
    """Generate Excel reports from VLM results"""
    
    def __init__(self, vlm_results_json: str, output_path: str = None):
        """
        Initialize report generator
        
        Args:
            vlm_results_json: Path to vlm_results.json
            output_path: Output Excel file path (optional)
        """
        self.results_path = Path(vlm_results_json)
        
        if not self.results_path.exists():
            raise FileNotFoundError(f"VLM results not found: {vlm_results_json}")
        
        # Load results
        with open(self.results_path, 'r') as f:
            self.data = json.load(f)
        
        self.metadata = self.data.get('metadata', {})
        self.results = self.data.get('results', [])
        self.stats = self.data.get('stats', {})
        
        # Output path
        if output_path:
            self.output_path = Path(output_path)
        else:
            self.output_path = self.results_path.parent / "errors_report.xlsx"
        
        logger.info(f"Loaded {len(self.results)} VLM results")
    
    def fuzzy_match_category(self, vlm_category: str) -> str:
        """
        Fuzzy match VLM category to standard categories
        
        Args:
            vlm_category: Category from VLM
        
        Returns:
            Matched standard category
        """
        vlm_lower = vlm_category.lower().strip()
        
        # Direct match
        for cat in ERROR_CATEGORIES:
            if cat.lower() == vlm_lower:
                return cat
        
        # Fuzzy matching rules
        if "dimension" in vlm_lower:
            if "missing" in vlm_lower:
                return "Dimensions Missing"
            elif "wrong" in vlm_lower or "error" in vlm_lower or "incorrect" in vlm_lower:
                return "Dimensions Wrong"
            else:
                return "Dimensions Wrong"  # Default
        
        if "tolerance" in vlm_lower:
            return "Tolerances"
        
        if "bom" in vlm_lower or "bill of material" in vlm_lower:
            return "BOM"
        
        if "hole" in vlm_lower or "callout" in vlm_lower:
            return "Hole Callout"
        
        if "title" in vlm_lower:
            return "Title block"
        
        if "view" in vlm_lower:
            return "Views"
        
        if "surface" in vlm_lower or "finish" in vlm_lower:
            return "Surface Finish"
        
        if "material" in vlm_lower:
            return "Material"
        
        if "heat" in vlm_lower or "treatment" in vlm_lower:
            return "Heat treatment Note"
        
        if "reference" in vlm_lower:
            return "Reference Wrong"
        
        if "ditto" in vlm_lower:
            return "Dittos"
        
        if "flame" in vlm_lower or "cut" in vlm_lower:
            return "Flame Cut Sheet"
        
        if "sheet" in vlm_lower:
            return "Sheets"
        
        # Default
        return "Others"
    
    def count_errors_by_category(self) -> Dict[str, int]:
        """Count errors by category"""
        
        counts = {cat: 0 for cat in ERROR_CATEGORIES}
        
        for result in self.results:
            vlm_category = result.get('error_category', 'Others')
            matched_category = self.fuzzy_match_category(vlm_category)
            counts[matched_category] += 1
        
        return counts
    
    def count_errors_by_severity(self) -> Dict[str, Dict[str, int]]:
        """Count errors by category and severity"""
        
        severity_counts = {}
        
        for cat in ERROR_CATEGORIES:
            severity_counts[cat] = {'Critical': 0, 'Major': 0, 'Minor': 0}
        
        for result in self.results:
            vlm_category = result.get('error_category', 'Others')
            matched_category = self.fuzzy_match_category(vlm_category)
            severity = result.get('severity', 'Minor')
            
            severity_counts[matched_category][severity] += 1
        
        return severity_counts
    
    def create_summary_sheet(self, wb):
        """Create Sheet 1: Summary"""
        
        ws = wb.create_sheet("Summary", 0)
        
        # Headers
        headers = [
            "Quality Source",
            "Project Name",
            "Employee",
            "Employee ID",
            "Date Checked",
            "Tool No",
            "Unit No",
            "GA - Sheet"
        ] + ERROR_CATEGORIES + ["Remarks"]
        
        ws.append(headers)
        
        # Style header
        header_fill = PatternFill(start_color="366092", end_color="366092", fill_type="solid")
        header_font = Font(bold=True, color="FFFFFF", size=11)
        
        for col_num, header in enumerate(headers, 1):
            cell = ws.cell(row=1, column=col_num)
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal='center', vertical='center')
        
        # Get error counts
        error_counts = self.count_errors_by_category()
        
        # Data row
        row_data = [
            self.metadata.get('quality_source', 'Not Found'),
            self.metadata.get('project_name', 'Not Found'),
            self.metadata.get('employee_name', 'Not Found'),
            self.metadata.get('employee_id', 'Not Found'),
            self.metadata.get('date_checked', 'Not Found'),
            self.metadata.get('tool_no', 'Not Found'),
            self.metadata.get('unit_no', 'Not Found'),
            'GA'  # Default
        ]
        
        # Add error counts
        for cat in ERROR_CATEGORIES:
            row_data.append(error_counts[cat])
        
        # Remarks
        row_data.append("2D QC - Automated Error Detection")
        
        ws.append(row_data)
        
        # Style data row
        for col_num in range(1, len(headers) + 1):
            cell = ws.cell(row=2, column=col_num)
            cell.alignment = Alignment(horizontal='center', vertical='center')
            
            # Highlight non-zero error counts
            if col_num > 8 and col_num <= (8 + len(ERROR_CATEGORIES)):
                value = cell.value
                if value and value > 0:
                    cell.fill = PatternFill(start_color="FFC7CE", end_color="FFC7CE", fill_type="solid")
                    cell.font = Font(bold=True, color="9C0006")
        
        # Adjust column widths
        for col_num, header in enumerate(headers, 1):
            if col_num <= 8:
                ws.column_dimensions[get_column_letter(col_num)].width = 20
            else:
                ws.column_dimensions[get_column_letter(col_num)].width = 12
        
        # Freeze header row
        ws.freeze_panes = ws['A2']
        
        logger.info("✅ Created Summary sheet")
    
    def create_details_sheet(self, wb):
        """Create Sheet 2: Error Details"""
        
        ws = wb.create_sheet("Error Details", 1)
        
        # Headers
        headers = [
            "Slide",
            "Cluster ID",
            "Error Category",
            "Description",
            "Severity",
            "Location",
            "Affected Items",
            "Crop Path",
            "Quality Score"
        ]
        
        ws.append(headers)
        
        # Style header
        header_fill = PatternFill(start_color="366092", end_color="366092", fill_type="solid")
        header_font = Font(bold=True, color="FFFFFF", size=11)
        
        for col_num, header in enumerate(headers, 1):
            cell = ws.cell(row=1, column=col_num)
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal='center', vertical='center')
        
        # Add data rows
        for result in self.results:
            # Match category
            vlm_category = result.get('error_category', 'Others')
            matched_category = self.fuzzy_match_category(vlm_category)
            
            # Affected items
            affected = result.get('affected_items', [])
            affected_str = ', '.join(affected) if affected else 'N/A'
            
            row_data = [
                result.get('slide', 'Unknown'),
                result.get('cluster_id', 'Unknown'),
                matched_category,
                result.get('description', 'No description'),
                result.get('severity', 'Minor'),
                result.get('location', 'Not specified'),
                affected_str,
                result.get('crop_path', 'N/A'),
                result.get('quality_score', 0)
            ]
            
            ws.append(row_data)
        
        # Style data rows
        for row_num in range(2, len(self.results) + 2):
            # Severity color coding
            severity_cell = ws.cell(row=row_num, column=5)
            severity = severity_cell.value
            
            if severity == 'Critical':
                severity_cell.fill = PatternFill(start_color="FF0000", end_color="FF0000", fill_type="solid")
                severity_cell.font = Font(bold=True, color="FFFFFF")
            elif severity == 'Major':
                severity_cell.fill = PatternFill(start_color="FFA500", end_color="FFA500", fill_type="solid")
                severity_cell.font = Font(bold=True, color="FFFFFF")
            elif severity == 'Minor':
                severity_cell.fill = PatternFill(start_color="FFFF00", end_color="FFFF00", fill_type="solid")
            
            # Center alignment
            for col_num in [1, 2, 3, 5, 9]:
                ws.cell(row=row_num, column=col_num).alignment = Alignment(horizontal='center', vertical='center')
            
            # Wrap text for description
            ws.cell(row=row_num, column=4).alignment = Alignment(wrap_text=True, vertical='top')
            ws.cell(row=row_num, column=6).alignment = Alignment(wrap_text=True, vertical='top')
        
        # Adjust column widths
        ws.column_dimensions['A'].width = 15  # Slide
        ws.column_dimensions['B'].width = 30  # Cluster ID
        ws.column_dimensions['C'].width = 20  # Category
        ws.column_dimensions['D'].width = 50  # Description
        ws.column_dimensions['E'].width = 12  # Severity
        ws.column_dimensions['F'].width = 30  # Location
        ws.column_dimensions['G'].width = 25  # Affected Items
        ws.column_dimensions['H'].width = 40  # Crop Path
        ws.column_dimensions['I'].width = 12  # Quality Score
        
        # Freeze header row
        ws.freeze_panes = ws['A2']
        
        logger.info(f"✅ Created Error Details sheet ({len(self.results)} errors)")
    
    def create_statistics_sheet(self, wb):
        """Create Sheet 3: Statistics"""
        
        ws = wb.create_sheet("Statistics", 2)
        
        # Title
        ws['A1'] = "Error Analysis Statistics"
        ws['A1'].font = Font(bold=True, size=14, color="366092")
        ws.merge_cells('A1:F1')
        
        # Headers
        headers = ["Error Category", "Total Count", "Critical", "Major", "Minor", "Percentage"]
        ws.append([])  # Empty row
        ws.append(headers)
        
        # Style header
        header_fill = PatternFill(start_color="366092", end_color="366092", fill_type="solid")
        header_font = Font(bold=True, color="FFFFFF", size=11)
        
        for col_num, header in enumerate(headers, 1):
            cell = ws.cell(row=3, column=col_num)
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal='center', vertical='center')
        
        # Get counts
        severity_counts = self.count_errors_by_severity()
        total_errors = len(self.results)
        
        # Add data rows (only categories with errors)
        row_num = 4
        for cat in ERROR_CATEGORIES:
            total = sum(severity_counts[cat].values())
            
            if total > 0:  # Only show categories with errors
                percentage = (total / total_errors * 100) if total_errors > 0 else 0
                
                row_data = [
                    cat,
                    total,
                    severity_counts[cat]['Critical'],
                    severity_counts[cat]['Major'],
                    severity_counts[cat]['Minor'],
                    f"{percentage:.1f}%"
                ]
                
                ws.append(row_data)
                
                # Style row
                for col_num in range(1, 7):
                    cell = ws.cell(row=row_num, column=col_num)
                    cell.alignment = Alignment(horizontal='center', vertical='center')
                    
                    # Highlight counts
                    if col_num == 2 and total > 0:
                        cell.font = Font(bold=True)
                
                row_num += 1
        
        # Add total row
        ws.append([])
        total_critical = sum(c['Critical'] for c in severity_counts.values())
        total_major = sum(c['Major'] for c in severity_counts.values())
        total_minor = sum(c['Minor'] for c in severity_counts.values())
        
        total_row = ["TOTAL", total_errors, total_critical, total_major, total_minor, "100.0%"]
        ws.append(total_row)
        
        # Style total row
        total_row_num = ws.max_row
        total_fill = PatternFill(start_color="D9D9D9", end_color="D9D9D9", fill_type="solid")
        total_font = Font(bold=True, size=11)
        
        for col_num in range(1, 7):
            cell = ws.cell(row=total_row_num, column=col_num)
            cell.fill = total_fill
            cell.font = total_font
            cell.alignment = Alignment(horizontal='center', vertical='center')
        
        # Adjust column widths
        ws.column_dimensions['A'].width = 25
        ws.column_dimensions['B'].width = 12
        ws.column_dimensions['C'].width = 12
        ws.column_dimensions['D'].width = 12
        ws.column_dimensions['E'].width = 12
        ws.column_dimensions['F'].width = 12
        
        # Add summary info
        ws.append([])
        ws.append([])
        ws.append(["Report Generated:", datetime.now().strftime("%Y-%m-%d %H:%M:%S")])
        ws.append(["Total Clusters Analyzed:", len(self.results)])
        ws.append(["Average Quality Score:", f"{sum(r.get('quality_score', 0) for r in self.results) / len(self.results):.1f}" if self.results else "N/A"])
        
        logger.info("✅ Created Statistics sheet")
    
    def create_custom_format_sheet(self, wb):
        """Create Sheet 1: Custom Format (User's Format)"""
        
        ws = wb.create_sheet("Error Report", 0)
        
        # Headers - EXACTLY like user's image
        headers = [
            "Project Name",
            "Employee",
            "Employee ID",
            "Quality Checker",
            "Employee ID",
            "Date Checked",
            "Tool No",
            "Unit No",
            "GA - Sheet",
            "Title_block",
            "Dittos",
            "Views",
            "Reference_Wrong",
            "Dimensions_Missing",
            "Dimensions_Wrong",
            "Tolerances",
            "Hole_Callout",
            "Surface_Finish",
            "Material",
            "Heat_treatment_Note",
            "Flame_Cut_Sheet",
            "BOM",
            "Others",
            "Sheets",
            "Remarks",
            "Quality Source"
        ]
        
        ws.append(headers)
        
        # Style header
        header_fill = PatternFill(start_color="D3D3D3", end_color="D3D3D3", fill_type="solid")
        header_font = Font(bold=True, size=10)
        
        for col_num, header in enumerate(headers, 1):
            cell = ws.cell(row=1, column=col_num)
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
        
        # Get error counts by category
        error_counts = self.count_errors_by_category()
        
        # Map categories to column names (handle spaces/underscores)
        category_map = {
            "Title block": "Title_block",
            "Dittos": "Dittos",
            "Views": "Views",
            "Reference Wrong": "Reference_Wrong",
            "Dimensions Missing": "Dimensions_Missing",
            "Dimensions Wrong": "Dimensions_Wrong",
            "Tolerances": "Tolerances",
            "Hole Callout": "Hole_Callout",
            "Surface Finish": "Surface_Finish",
            "Material": "Material",
            "Heat treatment Note": "Heat_treatment_Note",
            "Flame Cut Sheet": "Flame_Cut_Sheet",
            "BOM": "BOM",
            "Others": "Others",
            "Sheets": "Sheets"
        }
        
        # Build data row
        row_data = []
        
        # Metadata columns
        row_data.append(self.metadata.get('project_name', 'N/A'))
        row_data.append(self.metadata.get('employee_name', 'N/A'))
        row_data.append(self.metadata.get('employee_id', 'N/A'))
        row_data.append(self.metadata.get('employee_name', 'N/A'))  # Quality Checker (same as employee)
        row_data.append(self.metadata.get('employee_id', 'N/A'))  # Employee ID again
        row_data.append(self.metadata.get('date_checked', 'N/A'))
        row_data.append(self.metadata.get('tool_no', 'N/A'))
        row_data.append(self.metadata.get('unit_no', 'N/A'))
        row_data.append('GA')  # GA - Sheet (default)
        
        # Error counts - one column per category
        for cat_display, cat_col in category_map.items():
            count = error_counts.get(cat_display, 0)
            # Only show number if > 0, otherwise leave blank
            row_data.append(count if count > 0 else '')
        
        # Remarks and Quality Source
        total_errors = len(self.results)
        row_data.append(f"{total_errors}")  # Remarks (total count)
        row_data.append(self.metadata.get('quality_source', '2D QC'))
        
        ws.append(row_data)
        
        # Style data row
        for col_num in range(1, len(headers) + 1):
            cell = ws.cell(row=2, column=col_num)
            cell.alignment = Alignment(horizontal='center', vertical='center')
            
            # Highlight error counts
            if col_num >= 10 and col_num <= 24:  # Error count columns
                value = cell.value
                if value and value != '':
                    cell.fill = PatternFill(start_color="FFFF00", end_color="FFFF00", fill_type="solid")
                    cell.font = Font(bold=True)
        
        # Adjust column widths
        ws.column_dimensions['A'].width = 25  # Project Name
        ws.column_dimensions['B'].width = 20  # Employee
        ws.column_dimensions['C'].width = 12  # Employee ID
        ws.column_dimensions['D'].width = 20  # Quality Checker
        ws.column_dimensions['E'].width = 12  # Employee ID
        ws.column_dimensions['F'].width = 15  # Date Checked
        ws.column_dimensions['G'].width = 15  # Tool No
        ws.column_dimensions['H'].width = 12  # Unit No
        ws.column_dimensions['I'].width = 12  # GA-Sheet
        
        # Error columns - narrower
        for col in ['J', 'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X']:
            ws.column_dimensions[col].width = 10
        
        # Remarks and Quality Source
        ws.column_dimensions['Y'].width = 15
        ws.column_dimensions['Z'].width = 15
        
        # Freeze header row
        ws.freeze_panes = ws['A2']
        
        logger.info("✅ Created Error Report sheet (Custom Format)")
    
    def generate_report(self):
        """Generate complete Excel report"""
        
        logger.info("📊 Generating Excel report...")
        
        # Create workbook
        wb = openpyxl.Workbook()
        
        # Remove default sheet
        if 'Sheet' in wb.sheetnames:
            wb.remove(wb['Sheet'])
        
        # Create sheets
        self.create_custom_format_sheet(wb)  # NEW: Your format first!
        self.create_summary_sheet(wb)
        self.create_details_sheet(wb)
        self.create_statistics_sheet(wb)
        
        # Save workbook
        wb.save(str(self.output_path))
        
        logger.info(f"✅ Excel report saved: {self.output_path}")
        
        return str(self.output_path)


def main():
    """Command-line interface"""
    
    parser = argparse.ArgumentParser(description="Generate Excel report from VLM results")
    parser.add_argument("vlm_results", help="Path to vlm_results.json")
    parser.add_argument("-o", "--output", help="Output Excel file path")
    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose output")
    
    args = parser.parse_args()
    
    # Setup logging
    logger.remove()
    if args.verbose:
        logger.add(sys.stderr, level="DEBUG", format="<green>{time:HH:mm:ss}</green> | <level>{message}</level>")
    else:
        logger.add(sys.stderr, level="INFO", format="<green>{time:HH:mm:ss}</green> | <level>{message}</level>")
    
    try:
        # Generate report
        generator = ExcelReportGenerator(args.vlm_results, args.output)
        output_path = generator.generate_report()
        
        # Summary
        print(f"\n{'='*60}")
        print(f"✅ Excel Report Generated Successfully!")
        print(f"{'='*60}")
        print(f"📁 Output: {output_path}")
        print(f"📊 Total Errors: {len(generator.results)}")
        print(f"\n📈 Error Breakdown:")
        
        counts = generator.count_errors_by_category()
        for cat, count in sorted(counts.items(), key=lambda x: x[1], reverse=True):
            if count > 0:
                print(f"   {cat}: {count}")
        
        print(f"\n📝 Sheets Created:")
        print(f"   1. Error Report - Your custom format with error counts")
        print(f"   2. Summary - Error count overview")
        print(f"   3. Error Details - Complete error list")
        print(f"   4. Statistics - Category breakdown")
        
        if generator.metadata.get('project_name') != 'Not Found':
            print(f"\n📋 Metadata:")
            print(f"   Project: {generator.metadata.get('project_name', 'N/A')}")
            print(f"   Tool No: {generator.metadata.get('tool_no', 'N/A')}")
            print(f"   Unit No: {generator.metadata.get('unit_no', 'N/A')}")
        
        print(f"\n🎯 Report ready for review!")
        
    except Exception as e:
        logger.error(f"Failed to generate report: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()

#python src\step7_excel_report.py output\routing\2D-QC_T100309-U06-LR-001_SM_With-short-Codes\vlm_results.json -v