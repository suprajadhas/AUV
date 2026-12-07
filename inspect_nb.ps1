$nb = Get-Content 'C:\Users\Lenovo\Desktop\AUV\gate_detection_colab.ipynb' -Raw | ConvertFrom-Json
Write-Host ("Cells: " + $nb.Cells.Count)
for ($i = 0; $i -lt $nb.Cells.Count; $i++) {
    $c = $nb.Cells[$i]
    $src = ($c.source -join '')
    $display = $src.Substring(0, [Math]::Min(140, $src.Length)) -replace "`n", " | "
    Write-Host ("{0} [{1}] : {2}" -f $i, $c.cell_type, $display)
}
