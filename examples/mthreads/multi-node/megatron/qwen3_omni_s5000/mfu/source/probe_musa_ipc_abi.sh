#!/bin/bash
# Size of musaIpcMemHandle_t and the flag enum, from the SDK headers in the image.
D=/usr/local/musa/include
grep -rn -B2 -A6 "musaIpcMemHandle_t;" "$D" 2>/dev/null | head -n 30
echo "--- lazy peer access flag"
grep -rn "musaIpcMemLazyEnablePeerAccess" "$D" 2>/dev/null | head -n 5
echo "--- any struct definition"
grep -rn -A6 "typedef struct.*musaIpcMemHandle" "$D" 2>/dev/null | head -n 20
echo "--- compute it with a tiny C program"
cat > /tmp/hsize.c <<'EOF'
#include <stdio.h>
#include <musa_runtime_api.h>
int main(void){ printf("sizeof(musaIpcMemHandle_t)=%zu\n", sizeof(musaIpcMemHandle_t));
 printf("LazyEnablePeerAccess=%d\n", (int)musaIpcMemLazyEnablePeerAccess); return 0; }
EOF
command -v mcc >/dev/null && mcc -I/usr/local/musa/include /tmp/hsize.c -o /tmp/hsize 2>&1 | head -5 && /tmp/hsize
