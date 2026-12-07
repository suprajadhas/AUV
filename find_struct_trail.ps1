$c = Get-Content 'C:\Users\Lenovo\Desktop\AUV\gate_detection_colab.ipynb'
for ($i = 0; $i -lt $c.Count; $i++) {
    $line = $c[$i]
    # structural trailing comma: line is only whitespace + } or ] + comma
    if ($line -match '^\s*[}\]]\s*,\s*$') {
        Write-Host ("STRUCTURAL TRAILING LINE {0}: [{1}]" -f ($i + 1), $line)
    }
}
