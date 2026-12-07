$nb = Get-Content 'C:\Users\Lenovo\Desktop\AUV\gate_detection_colab.ipynb' -Raw | ConvertFrom-Json
for ($i = 0; $i -lt $nb.Cells.Count; $i++) {
    $c = $nb.Cells[$i]
    $src = ($c.source -join '')
    Write-Host ("================ CELL {0} [{1}] ================" -f $i, $c.cell_type)
    Write-Host $src
    Write-Host ""
}
