"""Unnormalized character error rate with auditable edit counts."""
def edit_counts(reference, prediction):
    n,m=len(reference),len(prediction)
    dp=[[0]*(m+1) for _ in range(n+1)]
    for i in range(n+1): dp[i][0]=i
    for j in range(m+1): dp[0][j]=j
    for i in range(1,n+1):
        for j in range(1,m+1):
            dp[i][j]=min(dp[i-1][j-1]+(reference[i-1]!=prediction[j-1]),dp[i-1][j]+1,dp[i][j-1]+1)
    i,j=n,m; s=d=ins=0
    while i or j:
        if i and j and dp[i][j]==dp[i-1][j-1]+(reference[i-1]!=prediction[j-1]):
            s+=int(reference[i-1]!=prediction[j-1]); i-=1; j-=1
        elif i and dp[i][j]==dp[i-1][j]+1:
            d+=1; i-=1
        else:
            ins+=1; j-=1
    return {'substitutions':s,'deletions':d,'insertions':ins,'distance':s+d+ins,'reference_chars':n,
            'cer':(s+d+ins)/n if n else (0.0 if not m else None)}

def summarize(rows):
    if not rows: return {'lines':0,'reference_chars':0,'cer':None}
    counts={k:sum(r['edits'][k] for r in rows) for k in ['substitutions','deletions','insertions','distance','reference_chars']}
    return {'lines':len(rows),**counts,'cer':counts['distance']/counts['reference_chars'],
            'exact_line_accuracy':sum(r['reference']==r['prediction'] for r in rows)/len(rows),
            'predicted_characters':sum(len(r['prediction']) for r in rows),
            'reference_oov_characters':sum(r['oov_chars'] for r in rows)}
