$path = 'C:\Users\Lenovo\Desktop\AUV\gate_detection_colab.ipynb'
$lines = Get-Content $path
$out = New-Object System.Collections.Generic.List[string]
$fixed = 0
for ($i = 0; $i -lt $lines.Count; $i++) {
    $cur = $lines[$i]
    $next = if ($i + 1 -lt $lines.Count) { $lines[$i + 1] } else { '' }
    $nextTrim = $next.Trim()
    # If current line is a quoted string ending with comma AND next line is ']' (end of source array),
    # remove the trailing comma (invalid JSON trailing comma).
    if ($cur -match '^\s*".*",\s*$' -and $nextTrim -eq ']') {
        $out.Add($cur.TrimEnd().TrimEnd(','))
        $fixed++
    } else {
        $out.Add($cur)
    }
}
# Also fix last cell: '  },' followed by ']' -> '  }'
for ($i = 0; $i -lt $out.Count - 1; $i++) {
    if ($out[$i] -match '^\s*},\s*$' -and $out[$i + 1].Trim() -eq ']') {
        $out[$i] = $out[$i].TrimEnd().TrimEnd(',')
        $fixed++
    }
}
$out | Set-Content $path -Encoding UTF8
Write-Host ("Fixed {0} trailing commas" -f $fixed)
