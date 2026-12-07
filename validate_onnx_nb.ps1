try {
    $o = Get-Content 'C:\Users\Lenovo\Desktop\AUV\gate_detection_onnx_export.ipynb' -Raw | ConvertFrom-Json -ErrorAction Stop
    Write-Host ("Valid JSON. Cells: " + $o.Cells.Count)
} catch {
    Write-Host ("ERROR: " + $_.Exception.Message)
}
