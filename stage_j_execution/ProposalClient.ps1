param([Parameter(Mandatory)][ValidateSet('LobAgentA','LobAgentB')][string]$Account,
      [Parameter(Mandatory)][string]$Inbox)
$ErrorActionPreference='Stop'
$pipe=[IO.Pipes.NamedPipeClientStream]::new('.', $env:LOBPCG_RESEARCH_PIPE, [IO.Pipes.PipeDirection]::InOut)
$requestId=[guid]::NewGuid().ToString('N')
$record=[ordered]@{protocol='stage-j-proposal-v2';request_id=$requestId;account=$Account;
                    status='pipe_disconnected';exit_code=$null;detail=$null}
$code=1
try {
    $pipe.Connect(10000)
    $writer=[IO.StreamWriter]::new($pipe)
    $writer.AutoFlush=$true
    $reader=[IO.StreamReader]::new($pipe)
    $writer.WriteLine((@{kind='proposal';account=$Account;inbox=$Inbox;request_id=$requestId} | ConvertTo-Json -Compress))
    $line=$reader.ReadLine()
    if ($null -eq $line) { throw 'Trusted proposal pipe disconnected before receipt' }
    $record.status='malformed_transport_receipt'
    $reply=$line | ConvertFrom-Json -ErrorAction Stop
    if ($reply.protocol -cne $record.protocol -or $reply.request_id -cne $requestId -or $reply.account -cne $Account) {
        throw 'Trusted proposal receipt identity mismatch'
    }
    if ($reply.status -ceq 'process_exited') {
        if ($null -eq $reply.exit_code -or
            ($reply.exit_code -isnot [int] -and $reply.exit_code -isnot [long]) -or
            $reply.exit_code -lt [int]::MinValue -or $reply.exit_code -gt [int]::MaxValue) {
            throw 'Trusted proposal receipt has no integer exit code'
        }
        $record.status='process_exited'
        $record.exit_code=[int]$reply.exit_code
        $code=$record.exit_code
    } elseif ($reply.status -cin @('launch_error','exit_code_unavailable','receipt_error','launch_timeout','request_rejected') -and
              $null -eq $reply.exit_code) {
        $record.status=$reply.status
        if ($reply.detail -match '^[A-Za-z]+Exception$') { $record.detail=$reply.detail }
    } else {
        throw 'Trusted proposal receipt has an unknown status'
    }
} catch {
    $record.detail=$_.Exception.GetType().Name
} finally {
    $pipe.Dispose()
    $file=[IO.File]::Open((Join-Path $Inbox 'transport.json'),[IO.FileMode]::CreateNew)
    try {
        $stream=[IO.StreamWriter]::new($file)
        try { $stream.WriteLine(($record | ConvertTo-Json -Compress)) }
        finally { $stream.Dispose() }
    } finally { $file.Dispose() }
}
if ($code -ne 0) { [Console]::Error.WriteLine("Stage J proposal transport: $($record.status), exit=$($record.exit_code)") }
exit $code
