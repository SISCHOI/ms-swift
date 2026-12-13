#!/bin/bash
# Print the smaps VMA block for the address given as $1 (hex, no 0x). Walks line by line, tracking
# the current VMA range; prints the header and the fields that reveal caching/IO attributes.
A=$((16#$1))
awk -v a="$A" '
  /^[0-9a-f]+-[0-9a-f]+ /{ lo=strtonum("0x" substr($1,1,index($1,"-")-1)); hi=strtonum("0x" substr($1,index($1,"-")+1)); inr=(a>=lo && a<hi); if(inr){print "  HDR:", $0} ; next }
  inr && /^(Rss|Pss|KernelPageSize|MMUPageSize|VmFlags|THPeligible|ProtectionKey|AnonHugePages):/{ print "      ", $0 }
' /proc/self/smaps
