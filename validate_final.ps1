try {
    $o = Get-Content 'C:\Users\Lenovo\Desktop\AUV\gate_detection_colab.ipynb' -Raw | ConvertFrom-Json -ErrorAction Stop
    Write-Host ("Valid JSON. Cells: " + $o.Cells.Count)
    $o.Cells | ForEach-Object {
        $ct = $_.cell_type
        $n = $_.source.Count
        Write-Host ("  {0} ({1} lines)" -f $ct, $n)
    }
} catch {
    Write-Host ("ERROR: " + $_.Exception.Message)
}
