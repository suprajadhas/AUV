try {
    $o = Get-Content 'C:\Users\Lenovo\Desktop\AUV\gate-detection-colab.ipynb' -Raw | ConvertFrom-Json -ErrorAction Stop
    Write-Host ("Valid JSON. Cells: " + $o.Cells.Count)
} catch {
    Write-Host ("ERROR: " + $_.Exception.Message)
}
