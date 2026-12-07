$c = Get-Content 'C:\Users\Lenovo\Desktop\AUV\gate_detection_colab.ipynb'
for ($i = 0; $i -lt $c.Count; $i++) {
    if ($c[$i] -match ',\s*$') {
        Write-Host ("LINE {0}: {1}" -f ($i + 1), $c[$i])
    }
}
