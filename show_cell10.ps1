$nb = Get-Content 'C:\Users\Lenovo\Desktop\AUV\gate_detection_colab.ipynb' -Raw | ConvertFrom-Json
$c = $nb.Cells[10]
$src = ($c.source -join '')
Write-Host "=== CELL 10 (training) source ==="
Write-Host $src
