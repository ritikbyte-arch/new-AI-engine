# Draws the SYNTHETIC Hindi-print bill with Windows' own text engine (WPF), which shapes Devanagari correctly.
# Pillow here has no complex-script layout and misplaces the vowel signs. Made-up numbers; run from any folder:
#   powershell -ExecutionPolicy Bypass -File evals\invoices\make_hindi_wpf.ps1
Add-Type -AssemblyName PresentationCore, PresentationFramework, WindowsBase
$out = Join-Path $PSScriptRoot 'samples\synthetic_hindi.png'
$dv = New-Object System.Windows.Media.DrawingVisual
$dc = $dv.RenderOpen()
$dc.DrawRectangle([System.Windows.Media.Brushes]::White, $null, (New-Object System.Windows.Rect 0, 0, 1560, 760))
$black = [System.Windows.Media.Brushes]::Black
$hindi = New-Object System.Windows.Media.FontFamily 'Mangal'
$latin = New-Object System.Windows.Media.FontFamily 'Arial'
function Put($text, $x, $y, $size, $family, [bool]$bold = $false) {
    $weight = if ($bold) { [System.Windows.FontWeights]::Bold } else { [System.Windows.FontWeights]::Normal }
    $tf = New-Object System.Windows.Media.Typeface $family, ([System.Windows.FontStyles]::Normal), $weight, ([System.Windows.FontStretches]::Normal)
    $ft = New-Object System.Windows.Media.FormattedText $text, ([System.Globalization.CultureInfo]::GetCultureInfo('hi-IN')), ([System.Windows.FlowDirection]::LeftToRight), $tf, $size, $black, 1.0
    $dc.DrawText($ft, (New-Object System.Windows.Point $x, $y))
}
Put 'शर्मा मेडिकल्स' 40 15 48 $hindi $true
Put 'टेस्ट रोड, वाराणसी   GSTIN: 09AAAAA0000A1Z5   डी.एल. नं: UP-TEST-001' 40 85 24 $hindi
Put 'कर चालान (GST INVOICE)' 900 25 32 $hindi $true
Put 'बिल नं: SM/26-27/0455' 900 80 26 $hindi
Put 'दिनांक: २२/१२/२०२६' 900 118 26 $hindi
Put 'मै. टेस्ट हॉस्पिटल स्टोर' 40 130 26 $hindi $true
$pen = New-Object System.Windows.Media.Pen $black, 1
$grey = New-Object System.Windows.Media.SolidColorBrush ([System.Windows.Media.Color]::FromRgb(232, 232, 232))
$dc.DrawRectangle($grey, $pen, (New-Object System.Windows.Rect 30, 200, 1510, 40))
$dc.DrawRectangle($null, $pen, (New-Object System.Windows.Rect 30, 200, 1510, 142))
$heads = @(@('क्र.', 40), @('उत्पाद का नाम', 90), @('HSN', 470), @('पैक', 570), @('मात्रा', 650), @('फ्री', 740), @('बैच नं.', 830), @('समाप्ति', 950), @('MRP', 1050), @('दर', 1130), @('छूट%', 1200), @('GST%', 1270), @('राशि', 1350))
foreach ($h in $heads) { Put $h[0] $h[1] 203 22 $hindi $true }
$rows = @(
    @('1', 'ACILOC 150MG TAB', '30049099', "10'T", '20', '', 'AC2601', '06/28', '45.00', '32.00', '5.00', '5.00', '638.40'),
    @('2', 'ABHOPE 50MG INJ', '30049099', '1VIAL', '12', '5+1', 'AB77X', '03/28', '950.00', '800.00', '5.00', '5.00', '7980.00'))
for ($r = 0; $r -lt $rows.Count; $r++) { for ($c = 0; $c -lt $heads.Count; $c++) { if ($rows[$r][$c]) { Put $rows[$r][$c] $heads[$c][1] (250 + $r * 46) 22 $latin } } }
Put 'कुल   8618.40' 900 455 26 $hindi
Put 'राउंड ऑफ   -0.40' 900 490 26 $hindi
Put 'कुल देय राशि  8618.00' 900 530 32 $hindi $true
$dc.Close()
$bmp = New-Object System.Windows.Media.Imaging.RenderTargetBitmap 1560, 760, 96, 96, ([System.Windows.Media.PixelFormats]::Pbgra32)
$bmp.Render($dv)
$enc = New-Object System.Windows.Media.Imaging.PngBitmapEncoder
$enc.Frames.Add([System.Windows.Media.Imaging.BitmapFrame]::Create($bmp))
$fs = [System.IO.File]::Create($out); $enc.Save($fs); $fs.Close()
Write-Output $out
