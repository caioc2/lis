/* Copyright (C) 2005 The Scalable Software Infrastructure Project. All rights reserved.

   Redistribution and use in source and binary forms, with or without
   modification, are permitted provided that the following conditions are met:
   1. Redistributions of source code must retain the above copyright
      notice, this list of conditions and the following disclaimer.
   2. Redistributions in binary form must reproduce the above copyright
      notice, this list of conditions and the following disclaimer in the
      documentation and/or other materials provided with the distribution.
   3. Neither the name of the project nor the names of its contributors
      may be used to endorse or promote products derived from this software
      without specific prior written permission.

   THIS SOFTWARE IS PROVIDED BY THE SCALABLE SOFTWARE INFRASTRUCTURE PROJECT
   ``AS IS'' AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED
   TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
   PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE SCALABLE SOFTWARE INFRASTRUCTURE
   PROJECT BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY,
   OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
   SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
   INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
   CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
   ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
   POSSIBILITY OF SUCH DAMAGE.
*/

/*
 * Author: Caio Souza (Tecgraf/PUC-Rio)
 *
 * The ideas of the overlap and of the restricted application come from:
 *   [1] Z. Chen, H. Liu, B. Yang, "Parallel Triangular Solvers on GPU", arXiv:1606.00541 [cs.MS], 2016
 *   [2] H. Wu, Z. Li, J. Shi, F. Yu, B. Zhang, "MP-RAS: A Multi-Parallel Restricted Additive Schwarz Preconditioner
 *       for Cardiac Electrophysiology Simulation", Applied Sciences 16 (2026) 3956, doi:10.3390/app16083956
 */

#ifdef HAVE_CONFIG_H
	#include "lis_config.h"
#else
#ifdef HAVE_CONFIG_WIN_H
	#include "lis_config_win.h"
#endif
#endif

#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include "lislib.h"

/************************************************
 * lis_precon_create_ilutblk
 * lis_precon_create_ilutras
 * lis_precon_create_ilukblk
 * lis_precon_update_ilukblk
 * lis_psolve_ilutblk
 * lis_psolveh_ilutblk
 ************************************************/

#define LIS_ILUTBLK_CHUNK 262144
#define LIS_ILUTBLK_HDR 16
#define LIS_ILUKBLK_SYMBOLIC 1
#define LIS_ILUKBLK_NUMERIC  2

struct LIS_ILUTBLK_ARENA
{
	void *head,*tail;
	LIS_SCALAR *cv;
	LIS_INT *ci;
	LIS_INT used,csz;
};

struct LIS_ILUTBLK_STRUCT
{
	LIS_MATRIX A;
	LIS_MATRIX_ILU L,U;
	LIS_SCALAR *diag,tol;
	LIS_INT n,nprocs,nmax,lfil;
	LIS_INT levfill,mode;	/* levfill<0: ILUT; otherwise ILU(levfill) with the LIS_ILUKBLK_* steps of mode */
	LIS_INT bad;
	LIS_INT *perm,*pos,*bptr,*bpos;
	struct LIS_ILUTBLK_ARENA *la,*ua;
	LIS_SCALAR *w,*wn;
	LIS_INT *jbuf,*iw;
};

#undef __FUNC__
#define __FUNC__ "lis_ilutblk_row"
static LIS_INT lis_ilutblk_row(struct LIS_ILUTBLK_ARENA *a, LIS_INT len, LIS_INT **index, LIS_SCALAR **value)
{
	char *c;

	if( len<=0 )
	{
		*index = NULL;
		*value = NULL;
		return LIS_SUCCESS;
	}
	if( len>a->csz )
	{
		/* A row longer than a chunk gets a chunk of its own; the current chunk stays in use */
		c = (char *)lis_malloc(LIS_ILUTBLK_HDR+len*(sizeof(LIS_SCALAR)+sizeof(LIS_INT)),"lis_ilutblk_row::row");
		if( c==NULL )
		{
			LIS_SETERR_MEM(LIS_ILUTBLK_HDR+len*(sizeof(LIS_SCALAR)+sizeof(LIS_INT)));
			return LIS_OUT_OF_MEMORY;
		}
		*(void **)c = a->head;
		if( a->head==NULL ) a->tail = c;
		a->head = c;
		*value = (LIS_SCALAR *)(c+LIS_ILUTBLK_HDR);
		*index = (LIS_INT *)(c+LIS_ILUTBLK_HDR+len*sizeof(LIS_SCALAR));
		return LIS_SUCCESS;
	}
	if( a->cv==NULL || a->used+len>a->csz )
	{
		c = (char *)lis_malloc(LIS_ILUTBLK_HDR+a->csz*(sizeof(LIS_SCALAR)+sizeof(LIS_INT)),"lis_ilutblk_row::chunk");
		if( c==NULL )
		{
			LIS_SETERR_MEM(LIS_ILUTBLK_HDR+a->csz*(sizeof(LIS_SCALAR)+sizeof(LIS_INT)));
			return LIS_OUT_OF_MEMORY;
		}
		*(void **)c = a->head;
		if( a->head==NULL ) a->tail = c;
		a->head = c;
		a->cv   = (LIS_SCALAR *)(c+LIS_ILUTBLK_HDR);
		a->ci   = (LIS_INT *)(c+LIS_ILUTBLK_HDR+a->csz*sizeof(LIS_SCALAR));
		a->used = 0;
	}
	*index = a->ci + a->used;
	*value = a->cv + a->used;
	a->used += len;
	return LIS_SUCCESS;
}

static void lis_ilutblk_attach(struct LIS_ILUTBLK_ARENA *a, LIS_INT na, LIS_MATRIX_ILU F)
{
	LIS_INT p;

	for(p=0;p<na;p++)
	{
		if( a[p].head==NULL ) continue;
		*(void **)a[p].tail = F->chunk;
		F->chunk = a[p].head;
	}
}

static LIS_INT lis_ilutblk_bfs(
	LIS_MATRIX A,
	LIS_INT is,
	LIS_INT ie,
	LIS_INT v0,
	LIS_INT vis,
	LIS_INT *mark,
	LIS_INT *ord,
	LIS_INT from)
{
	LIS_INT j,v,w,head,tail;

	head = from;
	tail = from;
	ord[tail++] = v0;
	mark[v0]    = vis;
	while( head<tail )
	{
		v = ord[head++];
		for(j=A->ptr[v];j<A->ptr[v+1];j++)
		{
			w = A->index[j];
			if( w>=is && w<ie && mark[w]!=vis )
			{
				mark[w]     = vis;
				ord[tail++] = w;
			}
		}
	}
	return tail-from;
}

/* -ilut_blk_rcm 1 (ILUT) or -ilu_blk_rcm 1 (ILU(k)) reorders the rows of each block by reverse Cuthill-McKee;
 * otherwise every block keeps its natural row order. */
static void lis_ilutblk_order(LIS_MATRIX A, LIS_INT nprocs, LIS_INT rcm, LIS_INT *perm, LIS_INT *pos)
{
	LIS_INT i,n,p,is,ie,k,v,cnt,t;
	LIS_INT *mark;

	n = A->n;
	for(i=0;i<n;i++) perm[i] = i;
	mark = NULL;
	if( rcm && nprocs>1 && n>=2*nprocs )
	{
		mark = (LIS_INT *)lis_malloc(n*sizeof(LIS_INT),"lis_ilutblk_order::mark");
	}
	if( mark!=NULL )
	{
		memset(mark,0,n*sizeof(LIS_INT));
		#ifdef _OPENMP
		#pragma omp parallel for schedule(dynamic,1) private(is,ie,i,k,v,cnt,t)
		#endif
		for(p=0;p<nprocs;p++)
		{
			LIS_GET_ISIE(p,nprocs,n,is,ie);
			if( ie-is<2 ) continue;
			cnt = lis_ilutblk_bfs(A,is,ie,is,1,mark,perm,is);
			v   = perm[is+cnt-1];
			k   = is;
			i   = is;
			while( 1 )
			{
				k += lis_ilutblk_bfs(A,is,ie,v,2,mark,perm,k);
				if( k>=ie ) break;
				while( mark[i]==2 ) i++;
				v = i;
			}
			for(i=0;i<(ie-is)/2;i++)
			{
				t = perm[is+i];
				perm[is+i] = perm[ie-1-i];
				perm[ie-1-i] = t;
			}
		}
		lis_free(mark);
	}
	#ifdef _OPENMP
	#pragma omp parallel for
	#endif
	for(i=0;i<n;i++) pos[perm[i]] = i;
}

static LIS_INT lis_ilutblk_find(LIS_INT *index, LIS_INT n, LIS_INT c)
{
	LIS_INT l,r,m;

	l = 0;
	r = n-1;
	while( l<=r )
	{
		m = (l+r)/2;
		if( index[m]==c ) return m;
		if( index[m]<c ) l = m+1;
		else             r = m-1;
	}
	return -1;
}

static LIS_INT lis_ilutblk_ring(
	LIS_MATRIX A,
	LIS_INT *perm,
	LIS_INT *pos,
	LIS_INT is,
	LIS_INT ie,
	LIS_REAL budget,
	LIS_INT **ring)
{
	LIS_INT i,j,jj,g,n,np,nu,keep;
	LIS_INT *rc,*rp;
	LIS_SCALAR *rw;

	n  = A->n;
	np = 0;
	for(i=is;i<ie;i++)
	{
		g = perm[i];
		for(j=A->ptr[g];j<A->ptr[g+1];j++)
		{
			jj = A->index[j];
			if( jj<n && (pos[jj]<is || pos[jj]>=ie) ) np++;
		}
	}
	rc = (LIS_INT *)lis_malloc((np+1)*sizeof(LIS_INT),"lis_ilutblk_ring::rc");
	rw = (LIS_SCALAR *)lis_malloc((np+1)*sizeof(LIS_SCALAR),"lis_ilutblk_ring::rw");
	rp = (LIS_INT *)lis_malloc((np+1)*sizeof(LIS_INT),"lis_ilutblk_ring::rp");
	if( rc==NULL || rw==NULL || rp==NULL )
	{
		lis_free2(3,rc,rw,rp);
		return -1;
	}
	np = 0;
	for(i=is;i<ie;i++)
	{
		g = perm[i];
		for(j=A->ptr[g];j<A->ptr[g+1];j++)
		{
			jj = A->index[j];
			if( jj<n && (pos[jj]<is || pos[jj]>=ie) )
			{
				rc[np] = pos[jj];
				rw[np] = fabs(A->value[j]);
				np++;
			}
		}
	}
	lis_sort_id(0,np-1,rc,rw);
	nu = 0;
	for(j=0;j<np;j++)
	{
		if( nu>0 && rc[nu-1]==rc[j] )
		{
			rw[nu-1] += rw[j];
		}
		else
		{
			rc[nu] = rc[j];
			rw[nu] = rw[j];
			nu++;
		}
	}

	keep = (LIS_INT)((double)budget*(ie-is));
	if( keep<nu )
	{
		for(j=0;j<nu;j++) rp[j] = j;
		lis_sort_di(0,nu-1,rw,rp);
		lis_sort_i(nu-keep,nu-1,rp);
		for(j=0;j<keep;j++) rp[j] = rc[rp[nu-keep+j]];
		for(j=0;j<keep;j++) rc[j] = rp[j];
	}
	else
	{
		keep = nu;
	}
	lis_free2(2,rw,rp);
	*ring = rc;
	return keep;
}

static LIS_INT lis_ilutblk_factor(struct LIS_ILUTBLK_STRUCT *f, LIS_INT p)
{
	LIS_INT err;
	LIS_INT j,k,l,g,is,ie,ro,nl,col,len,lenu,lenl,jpos,jrow,upos,unz;
	LIS_INT n,lfil,nmax,*perm,*pos,*E,*uidx,*tj,*ti;
	LIS_SCALAR t,tol,fact,lxu,*tw,*twn,*diag,*urow;
	LIS_REAL tnorm,tolnorm,rt;
	LIS_MATRIX A;
	LIS_MATRIX_ILU L,U;

	A         = f->A;
	L         = f->L;
	U         = f->U;
	n         = f->n;
	lfil      = f->lfil;
	nmax      = f->nmax;
	tol       = f->tol;
	perm      = f->perm;
	pos       = f->pos;
	diag      = f->diag;
	LIS_GET_ISIE(p,f->nprocs,n,is,ie);
	ro  = f->bptr[p];
	nl  = f->bptr[p+1]-ro;
	E   = f->bpos ? &f->bpos[ro] : NULL;
	tw  = &f->w[(size_t)p*((size_t)nmax+1)];
	twn = &f->wn[(size_t)p*nmax];
	tj  = &f->jbuf[(size_t)p*nmax];
	ti  = &f->iw[(size_t)p*nmax];

	for(l=0;l<nl;l++) ti[l] = -1;

	for(l=0;l<nl;l++)
	{
		g = perm[E ? E[l] : is+l];
		tnorm = 0;
		k = 0;

		lenu = 0;
		lenl = 0;
		tj[l] = l;
		tw[l] = 0;
		ti[l] = l;

		for(j=A->ptr[g];j<A->ptr[g+1];j++)
		{
			col = A->index[j];
			rt = fabs(A->value[j]);
			if( col>=n ) continue;
			col = pos[col];
			if( E )
			{
				col = lis_ilutblk_find(E,nl,col);
				if( col<0 ) continue;
			}
			else
			{
				if( col<is || col>=ie ) continue;
				col -= is;
			}
			/* A repeated off-diagonal column would overrun the row scratch */
			if( col!=l && ti[col]!=-1 ) return LIS_ERR_ILL_ARG;
			t = A->value[j];
			tnorm += rt;
			k++;
			if( col < l )
			{
				tj[lenl] = col;
				ti[col] = lenl;
				tw[lenl] = t;
				lenl++;
			}
			else if( col == l )
			{
				tw[l] = t;
			}
			else
			{
				lenu++;
				jpos = l + lenu;
				tj[jpos] = col;
				ti[col] = jpos;
				tw[jpos] = t;
			}
		}
		tnorm   = k ? tnorm / (double)k : 0.0;
		tolnorm = tol * tnorm;

		j = -1;
		len = 0;

		while( ++j < lenl )
		{
			jrow = tj[j];
			jpos = j;
			for(k=j+1;k<lenl;k++)
			{
				if( tj[k]<jrow )
				{
					jrow = tj[k];
					jpos = k;
				}
			}
			if( jpos!=j )
			{
				col = tj[j];
				tj[j] = tj[jpos];
				tj[jpos] = col;
				ti[jrow] = j;
				ti[col] = jpos;
				t = tw[j];
				tw[j] = tw[jpos];
				tw[jpos] = t;
			}
			fact = tw[j] * diag[ro+jrow];
			tw[j] = fact;
			ti[jrow] = -1;

			unz  = U->nnz[ro+jrow];
			uidx = U->index[ro+jrow];
			urow = U->value[ro+jrow];
			for(k=0;k<unz;k++)
			{
				col = uidx[k]-ro;
				jpos = ti[col];
				lxu = -fact * urow[k];

				if( fabs(lxu) < tolnorm && jpos==-1 ) continue;
				if( col >= l )
				{
					if( jpos == -1 )
					{
						lenu++;
						upos = l + lenu;
						tj[upos] = col;
						ti[col] = upos;
						tw[upos] = lxu;
					}
					else
					{
						tw[jpos] += lxu;
					}
				}
				else
				{
					if( jpos == -1 )
					{
						tj[lenl] = col;
						ti[col] = lenl;
						tw[lenl] = lxu;
						lenl++;
					}
					else
					{
						tw[jpos] += lxu;
					}
				}
			}
		}

		ti[l] = -1;
		for(j=0;j<lenu;j++)
		{
			ti[ tj[l+j+1] ] = -1;
		}

		diag[ro+l] = 1.0 / tw[l];
		rt = fabs(diag[ro+l]);
		if( !(rt>0.0) || !isfinite((double)rt) || !isfinite((double)fabs(tw[l])) )
		{
			#ifdef _OPENMP
			#pragma omp critical(lis_ilutblk_bad)
			#endif
			if( f->bad<0 || g<f->bad ) f->bad = g;
			return LIS_BREAKDOWN;
		}

		len = _min(lfil,lenl);
		for(j=0;j<lenl;j++)
		{
			twn[j] = -fabs(tw[j]);
			ti[j] = j;
		}
		lis_sort_di(0,lenl-1,twn,ti);
		lis_sort_i(0,len-1,ti);
		L->nnz[ro+l] = len;
		err = lis_ilutblk_row(&f->la[p],len,&L->index[ro+l],&L->value[ro+l]);
		if( err ) return err;
		for(j=0;j<len;j++)
		{
			jpos = ti[j];
			L->index[ro+l][j] = ro + tj[jpos];
			L->value[ro+l][j] = tw[jpos];
		}
		for(j=0;j<lenl;j++) ti[j] = -1;

		len = _min(lfil,lenu);
		for(j=0;j<lenu;j++)
		{
			twn[j] = -fabs(tw[l+j+1]);
			ti[j] = l+j+1;
		}
		lis_sort_di(0,lenu-1,twn,ti);
		lis_sort_i(0,len-1,ti);
		U->nnz[ro+l] = len;
		err = lis_ilutblk_row(&f->ua[p],len,&U->index[ro+l],&U->value[ro+l]);
		if( err ) return err;
		for(j=0;j<len;j++)
		{
			jpos = ti[j];
			U->index[ro+l][j] = ro + tj[jpos];
			U->value[ro+l][j] = tw[jpos];
		}
		for(j=0;j<lenu;j++) ti[j] = -1;
	}
	return LIS_SUCCESS;
}

/* ILU(k) of block p, row by row (IKJ), as the OpenMP ILU(k) of Lis 2.1.15 (lis_precon_iluk.c) did for
 * the rows of one thread. The symbolic step keeps a fill entry when its level is at most levfill and
 * stores the pattern of the row; the numeric step computes the values on that pattern. With both steps
 * a row is completed before the next one starts. The levels of the U rows are kept only while the
 * block is factorized (and not at all for ILU(0), where no fill is kept). */
#undef __FUNC__
#define __FUNC__ "lis_ilukblk_factor"
static LIS_INT lis_ilukblk_factor(struct LIS_ILUTBLK_STRUCT *f, LIS_INT p)
{
	LIS_INT err;
	LIS_INT j,k,l,g,is,ie,ro,nl,col,incl,incu,jpiv,jmin,kmin,it,ip,jpos,jrow,unz;
	/* lvp/lv (the levels of the U rows) are private to this call: plain malloc, not the lis_malloc registry */
	LIS_INT n,nmax,levfill,*perm,*pos,*tj,*ti,*lev,*lvp,*lv,*uidx,*lidx;
	size_t lvn,lvcap;
	LIS_SCALAR d,fact,*diag,*lval,*uval,*urow;
	LIS_REAL rt;
	LIS_MATRIX A;
	LIS_MATRIX_ILU L,U;

	A       = f->A;
	L       = f->L;
	U       = f->U;
	n       = f->n;
	nmax    = f->nmax;
	levfill = f->levfill;
	perm    = f->perm;
	pos     = f->pos;
	diag    = f->diag;
	LIS_GET_ISIE(p,f->nprocs,n,is,ie);
	ro  = f->bptr[p];
	nl  = f->bptr[p+1]-ro;
	ti  = &f->iw[(size_t)p*nmax];
	/* the numeric step alone (lis_precon_update_ilukblk) has only iw */
	tj  = f->jbuf ? &f->jbuf[(size_t)p*nmax] : NULL;
	lev = f->wn ? (LIS_INT *)&f->wn[(size_t)p*nmax] : NULL;
	lvp = NULL;
	lv  = NULL;
	lvn = 0;
	lvcap = 0;
	err = LIS_SUCCESS;

	if( (f->mode & LIS_ILUKBLK_SYMBOLIC) && levfill>0 )
	{
		lvp = (LIS_INT *)malloc((nl+1)*sizeof(LIS_INT));
		if( lvp==NULL ) return LIS_OUT_OF_MEMORY;
		lvp[0] = 0;
	}

	for(l=0;l<nl;l++) ti[l] = -1;

	for(l=0;l<nl;l++)
	{
		g = perm[is+l];
		if( f->mode & LIS_ILUKBLK_SYMBOLIC )
		{
			incl = 0;
			incu = l;
			for(j=A->ptr[g];j<A->ptr[g+1];j++)
			{
				col = A->index[j];
				if( col>=n ) continue;
				col = pos[col];
				if( col<is || col>=ie ) continue;
				col -= is;
				if( col==l ) continue;
				/* A repeated off-diagonal column would overrun the row scratch */
				if( ti[col]!=-1 ) { err = LIS_ERR_ILL_ARG; goto out; }
				if( col<l )
				{
					tj[incl]  = col;
					lev[incl] = 0;
					ti[col]   = incl++;
				}
				else
				{
					tj[incu]  = col;
					lev[incu] = 0;
					ti[col]   = incu++;
				}
			}

			jpiv = -1;
			while( ++jpiv < incl )
			{
				k = tj[jpiv];
				kmin = k;
				jmin = jpiv;
				for(j=jpiv+1;j<incl;j++)
				{
					if( tj[j]<kmin )
					{
						kmin = tj[j];
						jmin = j;
					}
				}
				if( jmin!=jpiv )
				{
					tj[jpiv] = kmin;
					tj[jmin] = k;
					ti[kmin] = jpiv;
					ti[k]    = jmin;
					j = lev[jpiv];
					lev[jpiv] = lev[jmin];
					lev[jmin] = j;
					k = kmin;
				}
				/* every fill entry has a level of at least 1 */
				if( levfill==0 ) continue;

				unz  = U->nnz[ro+k];
				uidx = U->index[ro+k];
				for(j=0;j<unz;j++)
				{
					col = uidx[j]-ro;
					it  = lv[lvp[k]+j] + lev[jpiv] + 1;
					if( it > levfill ) continue;
					ip = ti[col];
					if( ip==-1 )
					{
						if( col < l )
						{
							tj[incl]  = col;
							lev[incl] = it;
							ti[col]   = incl++;
						}
						else if( col > l )
						{
							tj[incu]  = col;
							lev[incu] = it;
							ti[col]   = incu++;
						}
					}
					else
					{
						lev[ip] = _min(lev[ip],it);
					}
				}
			}
			for(j=0;j<incl;j++) ti[tj[j]] = -1;
			for(j=l;j<incu;j++) ti[tj[j]] = -1;

			L->nnz[ro+l] = incl;
			err = lis_ilutblk_row(&f->la[p],incl,&L->index[ro+l],&L->value[ro+l]);
			if( err ) goto out;
			for(j=0;j<incl;j++) L->index[ro+l][j] = ro + tj[j];

			k = incu-l;
			U->nnz[ro+l] = k;
			err = lis_ilutblk_row(&f->ua[p],k,&U->index[ro+l],&U->value[ro+l]);
			if( err ) goto out;
			for(j=0;j<k;j++) U->index[ro+l][j] = ro + tj[l+j];

			if( lvp )
			{
				if( lvn+(size_t)k>lvcap )
				{
					size_t cap = _max(2*lvcap,lvn+(size_t)k+1024);
					LIS_INT *t = (LIS_INT *)realloc(lv,cap*sizeof(LIS_INT));
					if( t==NULL ) { err = LIS_OUT_OF_MEMORY; goto out; }
					lv    = t;
					lvcap = cap;
				}
				memcpy(&lv[lvn],&lev[l],k*sizeof(LIS_INT));
				lvn += k;
				lvp[l+1] = (LIS_INT)lvn;
			}
		}

		if( f->mode & LIS_ILUKBLK_NUMERIC )
		{
			lidx = L->index[ro+l];
			lval = L->value[ro+l];
			uidx = U->index[ro+l];
			uval = U->value[ro+l];
			for(j=0;j<L->nnz[ro+l];j++)
			{
				ti[lidx[j]-ro] = j;
				lval[j] = 0;
			}
			ti[l] = l;
			d = 0;
			for(j=0;j<U->nnz[ro+l];j++)
			{
				ti[uidx[j]-ro] = j;
				uval[j] = 0;
			}

			for(j=A->ptr[g];j<A->ptr[g+1];j++)
			{
				col = A->index[j];
				if( col>=n ) continue;
				col = pos[col];
				if( col<is || col>=ie ) continue;
				col -= is;
				jpos = ti[col];
				if( jpos==-1 ) continue;	/* not in the pattern (a refactorization with a new pattern) */
				if( col<l )       lval[jpos] = A->value[j];
				else if( col==l ) d = A->value[j];
				else              uval[jpos] = A->value[j];
			}

			for(j=0;j<L->nnz[ro+l];j++)
			{
				jrow = lidx[j]-ro;
				lval[j] *= diag[ro+jrow];
				fact = lval[j];

				unz  = U->nnz[ro+jrow];
				urow = U->value[ro+jrow];
				for(k=0;k<unz;k++)
				{
					col  = U->index[ro+jrow][k]-ro;
					jpos = ti[col];
					if( jpos==-1 ) continue;
					if( col<l )       lval[jpos] -= fact * urow[k];
					else if( col==l ) d -= fact * urow[k];
					else              uval[jpos] -= fact * urow[k];
				}
			}

			for(j=0;j<L->nnz[ro+l];j++) ti[lidx[j]-ro] = -1;
			ti[l] = -1;
			for(j=0;j<U->nnz[ro+l];j++) ti[uidx[j]-ro] = -1;

			diag[ro+l] = 1.0 / d;
			rt = fabs(diag[ro+l]);
			if( !(rt>0.0) || !isfinite((double)rt) || !isfinite((double)fabs(d)) )
			{
				#ifdef _OPENMP
				#pragma omp critical(lis_ilutblk_bad)
				#endif
				if( f->bad<0 || g<f->bad ) f->bad = g;
				err = LIS_BREAKDOWN;
				goto out;
			}
		}
	}

out:
	free(lvp);
	free(lv);
	return err;
}

/* Block-Jacobi factorization shared by ILUT (levfill<0, with the overlap of ILUT-RAS when budget>0)
 * and ILU(levfill) (mode: the LIS_ILUKBLK_* steps to run). */
#undef __FUNC__
#define __FUNC__ "lis_ilublk_create"
static LIS_INT lis_ilublk_create(LIS_SOLVER solver, LIS_PRECON precon, LIS_REAL budget, LIS_INT levfill, LIS_INT mode)
{
	LIS_INT	err;
	LIS_INT	i,j,k,p,g,is,ie,nl,nprocs,nmax,ntot,n,lfil,csz;
	LIS_SCALAR m;
	LIS_MATRIX A;
	LIS_MATRIX_ILU L=NULL,U=NULL;
	LIS_VECTOR D=NULL,temp=NULL;
	LIS_INT *bptr=NULL,*bpos=NULL,*rptr=NULL,*rindex=NULL,*fill=NULL,**ring=NULL,*perm=NULL;
	struct LIS_ILUTBLK_STRUCT f;
	double requested_fill;
	size_t work_bytes;

	LIS_DEBUG_FUNC_IN;

	memset(&f,0,sizeof(f));
	A      = solver->A;
	n      = A->n;
	f.A    = A;
	f.n    = n;
	f.tol  = solver->params[LIS_PARAMS_DROP-LIS_OPTIONS_LEN];
	m      = solver->params[LIS_PARAMS_RATE-LIS_OPTIONS_LEN];
	#ifdef _OPENMP
		requested_fill = n ? floor((double)A->nnz/(2.0*n))*(double)m : 0.0;
		nprocs = omp_get_max_threads();
	#else
		requested_fill = n ? ((double)A->nnz/(2.0*n))*(double)m : 0.0;
		nprocs = 1;
	#endif
	if( levfill>=0 ) requested_fill = 0.0;	/* the rate is an ILUT option */
	if( !isfinite(requested_fill) || requested_fill<0.0 ) return LIS_ERR_ILL_ARG;
	/* A row keeps at most n entries; this also avoids an out-of-range cast */
	lfil = requested_fill>=(double)n ? n : (LIS_INT)requested_fill;
	if( levfill>=0 ) lfil = 0;
	f.nprocs  = nprocs;
	f.bad     = -1;
	f.lfil    = lfil;
	f.levfill = levfill;
	f.mode    = mode;

	if( n<0 || (size_t)n>SIZE_MAX/(2*sizeof(LIS_INT)) ) return LIS_OUT_OF_MEMORY;
	perm = (LIS_INT *)lis_malloc(2*(size_t)n*sizeof(LIS_INT),"lis_precon_create_ilutblk::perm");
	if( perm==NULL )
	{
		LIS_SETERR_MEM(2*n*sizeof(LIS_INT));
		return LIS_OUT_OF_MEMORY;
	}
	f.perm = perm;
	f.pos  = &perm[n];
	lis_ilutblk_order(A,nprocs,levfill<0 ? solver->ilut_blk_rcm : solver->ilu_blk_rcm,f.perm,f.pos);

	bptr = (LIS_INT *)lis_malloc((nprocs+1)*sizeof(LIS_INT),"lis_precon_create_ilutblk::bptr");
	if( bptr==NULL )
	{
		LIS_SETERR_MEM((nprocs+1)*sizeof(LIS_INT));
		err = LIS_OUT_OF_MEMORY;
		goto fail;
	}
	f.bptr = bptr;

	for(p=0;p<nprocs;p++) bptr[p+1] = 0;
	if( budget>0.0 )
	{
		ring = (LIS_INT **)lis_malloc(nprocs*sizeof(LIS_INT *),"lis_precon_create_ilutblk::ring");
		if( ring==NULL )
		{
			LIS_SETERR_MEM(nprocs*sizeof(LIS_INT *));
			err = LIS_OUT_OF_MEMORY;
			goto fail;
		}
		err = LIS_SUCCESS;
		#ifdef _OPENMP
		#pragma omp parallel for schedule(dynamic,1) private(is,ie)
		#endif
		for(p=0;p<nprocs;p++)
		{
			LIS_GET_ISIE(p,nprocs,n,is,ie);
			bptr[p+1] = lis_ilutblk_ring(A,f.perm,f.pos,is,ie,budget,&ring[p]);
			if( bptr[p+1]<0 )
			{
				bptr[p+1] = 0;
				ring[p]   = NULL;
				#ifdef _OPENMP
				#pragma omp critical(lis_ilutblk_err)
				#endif
				err = LIS_OUT_OF_MEMORY;
			}
		}
		if( err )
		{
			LIS_SETERR_MEM(n*sizeof(LIS_INT));
			goto fail;
		}
	}

	bptr[0] = 0;
	nmax    = 0;
	for(p=0;p<nprocs;p++)
	{
		LIS_GET_ISIE(p,nprocs,n,is,ie);
		nl        = ie-is+bptr[p+1];
		nmax      = _max(nmax,nl);
		bptr[p+1] = bptr[p]+nl;
	}
	ntot = bptr[nprocs];
	f.nmax = nmax;

	bpos   = NULL;
	rptr   = NULL;
	rindex = NULL;
	if( ring )
	{
		bpos   = (LIS_INT *)lis_malloc(ntot*sizeof(LIS_INT),"lis_precon_create_ilutblk::bindex");
		rptr   = (LIS_INT *)lis_malloc((n+1)*sizeof(LIS_INT),"lis_precon_create_ilutblk::rptr");
		rindex = (LIS_INT *)lis_malloc(ntot*sizeof(LIS_INT),"lis_precon_create_ilutblk::rindex");
		fill   = (LIS_INT *)lis_malloc((n+1)*sizeof(LIS_INT),"lis_precon_create_ilutblk::fill");
		if( bpos==NULL || rptr==NULL || rindex==NULL || fill==NULL )
		{
			LIS_SETERR_MEM(ntot*sizeof(LIS_INT));
			err = LIS_OUT_OF_MEMORY;
			goto fail;
		}
		for(p=0;p<nprocs;p++)
		{
			LIS_GET_ISIE(p,nprocs,n,is,ie);
			nl = bptr[p+1]-bptr[p]-(ie-is);
			k  = bptr[p];
			for(j=0;j<nl && ring[p][j]<is;j++) bpos[k++] = ring[p][j];
			for(i=is;i<ie;i++) bpos[k++] = i;
			for(;j<nl;j++) bpos[k++] = ring[p][j];
			lis_free(ring[p]);
		}
		lis_free(ring);
		ring = NULL;
		for(i=0;i<=n;i++) rptr[i] = 0;
		for(i=0;i<ntot;i++) rptr[f.perm[bpos[i]]+1]++;
		for(i=0;i<n;i++) rptr[i+1] += rptr[i];
		for(i=0;i<n;i++) fill[i] = rptr[i]+1;
		for(p=0;p<nprocs;p++)
		{
			LIS_GET_ISIE(p,nprocs,n,is,ie);
			for(i=bptr[p];i<bptr[p+1];i++)
			{
				g = f.perm[bpos[i]];
				if( bpos[i]>=is && bpos[i]<ie ) rindex[rptr[g]] = i;
				else                            rindex[fill[g]++] = i;
			}
		}
		lis_free(fill);
		fill = NULL;
	}
	f.bpos = bpos;

	err = lis_matrix_ilu_create(ntot,1,&L);
	if( err ) goto fail;
	err = lis_matrix_ilu_create(ntot,1,&U);
	if( err ) goto fail;
	err = lis_matrix_ilu_setCR(L);
	if( err ) goto fail;
	err = lis_matrix_ilu_setCR(U);
	if( err ) goto fail;
	err = lis_vector_create(A->comm,&D);
	if( err ) goto fail;
	err = lis_vector_set_size(D,ntot,0);
	if( err ) goto fail;
	f.L    = L;
	f.U    = U;
	f.diag = D->value;
	#ifdef USE_QUAD_PRECISION
	if( solver->options[LIS_OPTIONS_PRECISION]!=LIS_PRECISION_DEFAULT )
		err = lis_vector_createex(LIS_PRECISION_QUAD,A->comm,&temp);
	else
	#endif
	err = lis_vector_create(A->comm,&temp);
	if( err ) goto fail;
	err = lis_vector_set_size(temp,ntot,0);
	if( err ) goto fail;

	f.la =
		(struct LIS_ILUTBLK_ARENA *)lis_malloc(
			2*nprocs*sizeof(struct LIS_ILUTBLK_ARENA),
			"lis_precon_create_ilutblk::arena");
	if( f.la==NULL )
	{
		LIS_SETERR_MEM(2*nprocs*sizeof(struct LIS_ILUTBLK_ARENA));
		err = LIS_OUT_OF_MEMORY;
		goto fail;
	}
	f.ua = &f.la[nprocs];
	memset(f.la,0,2*nprocs*sizeof(struct LIS_ILUTBLK_ARENA));
	csz = (LIS_INT)(((double)A->nnz/n)*nmax/16.0);
	csz = _max(4096,_min(LIS_ILUTBLK_CHUNK,csz));
	csz = _max(csz,lfil+1);
	for(p=0;p<2*nprocs;p++) f.la[p].csz = csz;

	/* Check the scratch size before multiplying */
	if( (size_t)nmax>(SIZE_MAX-sizeof(LIS_SCALAR))/(2*(sizeof(LIS_SCALAR)+sizeof(LIS_INT))) ||
	    (size_t)nprocs>SIZE_MAX/(sizeof(LIS_SCALAR)+2*(size_t)nmax*(sizeof(LIS_SCALAR)+sizeof(LIS_INT))) )
	{
		err = LIS_OUT_OF_MEMORY;
		goto fail;
	}
	work_bytes = (size_t)nprocs*(sizeof(LIS_SCALAR)+2*(size_t)nmax*(sizeof(LIS_SCALAR)+sizeof(LIS_INT)));
	f.w = (LIS_SCALAR *)lis_malloc(work_bytes,"lis_precon_create_ilutblk::w");
	if( f.w==NULL )
	{
		LIS_SETERR_MEM(work_bytes);
		err = LIS_OUT_OF_MEMORY;
		goto fail;
	}
	f.wn   = f.w + (size_t)nprocs*((size_t)nmax+1);
	f.jbuf = (LIS_INT *)(f.wn + (size_t)nprocs*nmax);
	f.iw   = f.jbuf + (size_t)nprocs*nmax;

	err = LIS_SUCCESS;
	#ifdef _OPENMP
	#pragma omp parallel for schedule(dynamic,1)
	#endif
	for(p=0;p<nprocs;p++)
	{
		LIS_INT e = levfill<0 ? lis_ilutblk_factor(&f,p) : lis_ilukblk_factor(&f,p);
		if( e )
		{
			#ifdef _OPENMP
			#pragma omp critical(lis_ilutblk_err)
			#endif
			if( err==LIS_SUCCESS || e==LIS_BREAKDOWN ) err = e;
		}
	}
	lis_free(f.w);
	f.w = NULL;

	lis_ilutblk_attach(f.la,nprocs,L);
	lis_ilutblk_attach(f.ua,nprocs,U);
	lis_free(f.la);
	f.la = NULL;
	if( err )
	{
		if( err==LIS_BREAKDOWN )
		{
			LIS_SETERR2(LIS_BREAKDOWN,"%s: zero or non-finite pivot at row %D (0-based)\n",levfill<0?"ILUT":"ILU",f.bad);
		}
		else if( err==LIS_ERR_ILL_ARG )
		{
			LIS_SETERR1(LIS_ERR_ILL_ARG,"%s: duplicate off-diagonal entry in a block row\n",levfill<0?"ILUT":"ILU");
		}
		else
		{
			LIS_SETERR1(LIS_ERR_OUT_OF_MEMORY,"%s: out of memory while factorizing the blocks\n",levfill<0?"ILUT":"ILU");
		}
		goto fail;
	}

	if( bpos )
	{
		for(i=0;i<ntot;i++) bpos[i] = f.perm[bpos[i]];
		lis_free(perm);
		precon->bindex = bpos;
	}
	else
	{
		precon->bindex = perm;
	}
	precon->bptr   = bptr;
	precon->nblk   = nprocs;
	precon->rptr   = rptr;
	precon->rindex = rindex;
	precon->temp   = temp;
	precon->L = L;
	precon->U = U;
	precon->D = D;

	LIS_DEBUG_FUNC_OUT;
	return LIS_SUCCESS;

fail:
	lis_free(f.w);
	if( f.la )
	{
		lis_ilutblk_attach(f.la,nprocs,L);
		lis_ilutblk_attach(f.ua,nprocs,U);
		lis_free(f.la);
	}
	if( ring )
	{
		for(p=0;p<nprocs;p++) lis_free(ring[p]);
		lis_free(ring);
	}
	lis_free(fill);
	lis_free2(5,perm,bptr,bpos,rptr,rindex);
	lis_matrix_ilu_destroy(L);
	lis_matrix_ilu_destroy(U);
	lis_vector_destroy(D);
	lis_vector_destroy(temp);
	return err;
}

#undef __FUNC__
#define __FUNC__ "lis_precon_create_ilutblk"
LIS_INT lis_precon_create_ilutblk(LIS_SOLVER solver, LIS_PRECON precon, LIS_REAL budget)
{
	return lis_ilublk_create(solver,precon,budget,-1,0);
}

/* Block-Jacobi ILU(k) on CSR. With symbolic_only the pattern is built and the values are left to
 * lis_precon_update_ilukblk (the precon reuse of lis_precon_psd_create / lis_precon_psd_update). */
#undef __FUNC__
#define __FUNC__ "lis_precon_create_ilukblk"
LIS_INT lis_precon_create_ilukblk(LIS_SOLVER solver, LIS_PRECON precon, LIS_INT symbolic_only)
{
	LIS_INT levfill;

	levfill = solver->options[LIS_OPTIONS_FILL];
	if( levfill<0 ) return LIS_ERR_ILL_ARG;
	return lis_ilublk_create(solver,precon,0.0,levfill,
		symbolic_only ? LIS_ILUKBLK_SYMBOLIC : (LIS_ILUKBLK_SYMBOLIC|LIS_ILUKBLK_NUMERIC));
}

/* Recomputes the values of a block ILU(k) on the pattern it has, from the CSR matrix solver->A
 * (same size, same blocks and row order as when the pattern was built). */
#undef __FUNC__
#define __FUNC__ "lis_precon_update_ilukblk"
LIS_INT lis_precon_update_ilukblk(LIS_SOLVER solver, LIS_PRECON precon)
{
	LIS_INT err,p,nmax,nprocs;
	struct LIS_ILUTBLK_STRUCT f;

	LIS_DEBUG_FUNC_IN;

	if( precon->bptr==NULL || precon->bindex==NULL || precon->rptr!=NULL || precon->L==NULL || precon->U==NULL ||
	    precon->D==NULL || solver->A->n!=precon->bptr[precon->nblk] ) return LIS_ERR_ILL_ARG;

	memset(&f,0,sizeof(f));
	nprocs    = precon->nblk;
	f.A       = solver->A;
	f.n       = solver->A->n;
	f.L       = precon->L;
	f.U       = precon->U;
	f.diag    = precon->D->value;
	f.nprocs  = nprocs;
	f.bad     = -1;
	f.levfill = solver->options[LIS_OPTIONS_FILL];
	f.mode    = LIS_ILUKBLK_NUMERIC;
	f.perm    = precon->bindex;
	f.pos     = &precon->bindex[f.n];
	f.bptr    = precon->bptr;
	nmax = 0;
	for(p=0;p<nprocs;p++) nmax = _max(nmax,precon->bptr[p+1]-precon->bptr[p]);
	f.nmax = nmax;
	f.iw = (LIS_INT *)lis_malloc(((size_t)nprocs*nmax+1)*sizeof(LIS_INT),"lis_precon_update_ilukblk::iw");
	if( f.iw==NULL )
	{
		LIS_SETERR_MEM(((size_t)nprocs*nmax+1)*sizeof(LIS_INT));
		return LIS_OUT_OF_MEMORY;
	}

	err = LIS_SUCCESS;
	#ifdef _OPENMP
	#pragma omp parallel for schedule(dynamic,1)
	#endif
	for(p=0;p<nprocs;p++)
	{
		LIS_INT e = lis_ilukblk_factor(&f,p);
		if( e )
		{
			#ifdef _OPENMP
			#pragma omp critical(lis_ilutblk_err)
			#endif
			if( err==LIS_SUCCESS || e==LIS_BREAKDOWN ) err = e;
		}
	}
	lis_free(f.iw);
	if( err==LIS_BREAKDOWN )
	{
		LIS_SETERR1(LIS_BREAKDOWN,"ILU: zero or non-finite pivot at row %D (0-based)\n",f.bad);
	}

	LIS_DEBUG_FUNC_OUT;
	return err;
}

#undef __FUNC__
#define __FUNC__ "lis_precon_create_ilutras"
LIS_INT lis_precon_create_ilutras(LIS_SOLVER solver, LIS_PRECON precon)
{
	LIS_INT	err;
	LIS_REAL budget;
	LIS_MATRIX A,B;

	LIS_DEBUG_FUNC_IN;

	budget = solver->params[LIS_PARAMS_ILUTRAS_BUDGET-LIS_OPTIONS_LEN];
	budget = _min(0.5,_max(0.05,budget));

	switch( solver->A->matrix_type )
	{
	case LIS_MATRIX_CSR:
		err = lis_precon_create_ilutblk(solver,precon,budget);
		break;
	default:
		A = solver->A;
		err = lis_matrix_duplicate(A,&B);
		if( err ) return err;
		lis_matrix_set_type(B,LIS_MATRIX_CSR);
		err = lis_matrix_convert(A,B);
		if( err ) { lis_matrix_destroy(B); return err; }
		solver->A = B;
		err = lis_precon_create_ilutblk(solver,precon,budget);
		lis_matrix_destroy(B);
		solver->A = A;
		break;
	}

	LIS_DEBUG_FUNC_OUT;
	return err;
}

#undef __FUNC__
#define __FUNC__ "lis_psolve_ilutblk"
LIS_INT lis_psolve_ilutblk(LIS_SOLVER solver, LIS_VECTOR B, LIS_VECTOR X)
{
	LIS_INT i,j,jj,n;
	LIS_INT nprocs,p;
	LIS_INT *bptr,*bindex,*rptr,*rindex,*ri;
	LIS_SCALAR t,*b,*x,*y,*diag,*rv;
	LIS_MATRIX_ILU L,U;
	LIS_PRECON precon;
	LIS_QUAD_DECLAR;
	#ifdef USE_QUAD_PRECISION
		LIS_SCALAR *bsl,*xl,*yl;
	#endif

	LIS_DEBUG_FUNC_IN;

	precon = solver->precon;
	L      = precon->L;
	U      = precon->U;
	bptr   = precon->bptr;
	bindex = precon->bindex;
	rptr   = precon->rptr;
	rindex = precon->rindex;
	diag   = precon->D->value;
	y = precon->temp->value;
	b = B->value;
	x = X->value;
	n = solver->A->n;
	nprocs = precon->nblk;

	#ifdef USE_QUAD_PRECISION
		if( B->precision!=LIS_PRECISION_DEFAULT )
		{
			bsl = B->value_lo;
			xl  = X->value_lo;
			yl  = precon->temp->value_lo;
			#ifndef USE_SSE2
				#pragma omp parallel private(i,j,jj,p1,p2,tq,bhi,blo,chi,clo,sh,sl,th,tl,eh,el)
			#else
				#pragma omp parallel private(i,j,jj,bh,ch,sh,wh,th,bl,cl,sl,wl,tl,p1,p2,t0,t1,t2,eh)
			#endif
			{
				#pragma omp for schedule(static,1)
				for(p=0;p<nprocs;p++)
				{
					for(i=bptr[p];i<bptr[p+1];i++)
					{
						y[i]  = b[bindex[i]];
						yl[i] = bsl[bindex[i]];
						for(j=0;j<L->nnz[i];j++)
						{
							jj = L->index[i][j];
							#ifndef USE_SSE2
								LIS_QUAD_FMAD(y[i],yl[i],y[i],yl[i],y[jj],yl[jj],-L->value[i][j]);
							#else
								LIS_QUAD_FMAD_SSE2(y[i],yl[i],y[i],yl[i],y[jj],yl[jj],-L->value[i][j]);
							#endif
						}
					}
					for(i=bptr[p+1]-1;i>=bptr[p];i--)
					{
						for(j=0;j<U->nnz[i];j++)
						{
							jj = U->index[i][j];
							#ifndef USE_SSE2
								LIS_QUAD_FMAD(y[i],yl[i],y[i],yl[i],y[jj],yl[jj],-U->value[i][j]);
							#else
								LIS_QUAD_FMAD_SSE2(y[i],yl[i],y[i],yl[i],y[jj],yl[jj],-U->value[i][j]);
							#endif
						}
						#ifndef USE_SSE2
							LIS_QUAD_MULD(y[i],yl[i],y[i],yl[i],diag[i]);
						#else
							LIS_QUAD_MULD_SSE2(y[i],yl[i],y[i],yl[i],diag[i]);
						#endif
						if( rptr==NULL )
						{
							x[bindex[i]]  = y[i];
							xl[bindex[i]] = yl[i];
						}
					}
				}
				if( rptr!=NULL )
				{
					#pragma omp for
					for(i=0;i<n;i++)
					{
						x[i]  = y[rindex[rptr[i]]];
						xl[i] = yl[rindex[rptr[i]]];
					}
				}
			}
			LIS_DEBUG_FUNC_OUT;
			return LIS_SUCCESS;
		}
	#endif

	#ifdef _OPENMP
	#pragma omp parallel private(i,j,jj,t,ri,rv)
	#endif
	{
		#ifdef _OPENMP
		#pragma omp for schedule(static,1)
		#endif
		for(p=0;p<nprocs;p++)
		{
			for(i=bptr[p];i<bptr[p+1];i++)
			{
				t  = b[bindex[i]];
				ri = L->index[i];
				rv = L->value[i];
				for(j=0,jj=L->nnz[i];j<jj;j++)
				{
					t -= rv[j] * y[ri[j]];
				}
				y[i] = t;
			}
			for(i=bptr[p+1]-1;i>=bptr[p];i--)
			{
				t  = y[i];
				ri = U->index[i];
				rv = U->value[i];
				for(j=0,jj=U->nnz[i];j<jj;j++)
				{
					t -= rv[j] * y[ri[j]];
				}
				y[i] = diag[i] * t;
				if( rptr==NULL ) x[bindex[i]] = y[i];
			}
		}
		if( rptr!=NULL )
		{
			#ifdef _OPENMP
			#pragma omp for
			#endif
			for(i=0;i<n;i++)
			{
				x[i] = y[rindex[rptr[i]]];
			}
		}
	}

	LIS_DEBUG_FUNC_OUT;
	return LIS_SUCCESS;
}

#undef __FUNC__
#define __FUNC__ "lis_psolveh_ilutblk"
LIS_INT lis_psolveh_ilutblk(LIS_SOLVER solver, LIS_VECTOR B, LIS_VECTOR X)
{
	LIS_INT i,j,jj,n;
	LIS_INT nprocs,p;
	LIS_INT *bptr,*bindex,*rptr,*rindex,*ri;
	LIS_SCALAR t,*b,*x,*y,*diag,*rv;
	LIS_MATRIX_ILU L,U;
	LIS_PRECON precon;
	LIS_QUAD_DECLAR;
	#ifdef USE_QUAD_PRECISION
		LIS_SCALAR *bsl,*xl,*yl;
	#endif

	LIS_DEBUG_FUNC_IN;

	precon = solver->precon;
	L      = precon->L;
	U      = precon->U;
	bptr   = precon->bptr;
	bindex = precon->bindex;
	rptr   = precon->rptr;
	rindex = precon->rindex;
	diag   = precon->D->value;
	y = precon->temp->value;
	b = B->value;
	x = X->value;
	n = solver->A->n;
	nprocs = precon->nblk;

	#ifdef USE_QUAD_PRECISION
		if( B->precision!=LIS_PRECISION_DEFAULT )
		{
			bsl = B->value_lo;
			xl  = X->value_lo;
			yl  = precon->temp->value_lo;
			#ifndef USE_SSE2
				#pragma omp parallel private(i,j,jj,p1,p2,tq,bhi,blo,chi,clo,sh,sl,th,tl,eh,el)
			#else
				#pragma omp parallel private(i,j,jj,bh,ch,sh,wh,th,bl,cl,sl,wl,tl,p1,p2,t0,t1,t2,eh)
			#endif
			{
				#pragma omp for schedule(static,1)
				for(p=0;p<nprocs;p++)
				{
					for(i=bptr[p];i<bptr[p+1];i++)
					{
						jj = bindex[i];
						if( rptr==NULL || rindex[rptr[jj]]==i )
						{
							y[i]  = b[jj];
							yl[i] = bsl[jj];
						}
						else
						{
							y[i]  = 0.0;
							yl[i] = 0.0;
						}
					}
					for(i=bptr[p];i<bptr[p+1];i++)
					{
						#ifndef USE_SSE2
							LIS_QUAD_MULD(y[i],yl[i],y[i],yl[i],conj(diag[i]));
						#else
							LIS_QUAD_MULD_SSE2(y[i],yl[i],y[i],yl[i],conj(diag[i]));
						#endif
						for(j=0;j<U->nnz[i];j++)
						{
							jj = U->index[i][j];
							#ifndef USE_SSE2
								LIS_QUAD_FMAD(y[jj],yl[jj],y[jj],yl[jj],y[i],yl[i],-conj(U->value[i][j]));
							#else
								LIS_QUAD_FMAD_SSE2(y[jj],yl[jj],y[jj],yl[jj],y[i],yl[i],-conj(U->value[i][j]));
							#endif
						}
					}
					for(i=bptr[p+1]-1;i>=bptr[p];i--)
					{
						if( rptr==NULL )
						{
							x[bindex[i]]  = y[i];
							xl[bindex[i]] = yl[i];
						}
						for(j=0;j<L->nnz[i];j++)
						{
							jj = L->index[i][j];
							#ifndef USE_SSE2
								LIS_QUAD_FMAD(y[jj],yl[jj],y[jj],yl[jj],y[i],yl[i],-conj(L->value[i][j]));
							#else
								LIS_QUAD_FMAD_SSE2(y[jj],yl[jj],y[jj],yl[jj],y[i],yl[i],-conj(L->value[i][j]));
							#endif
						}
					}
				}
				if( rptr!=NULL )
				{
					#pragma omp for
					for(i=0;i<n;i++)
					{
						x[i]  = 0.0;
						xl[i] = 0.0;
						for(j=rptr[i];j<rptr[i+1];j++)
						{
							jj = rindex[j];
							#ifndef USE_SSE2
								LIS_QUAD_ADD(x[i],xl[i],x[i],xl[i],y[jj],yl[jj]);
							#else
								LIS_QUAD_ADD_SSE2(x[i],xl[i],x[i],xl[i],y[jj],yl[jj]);
							#endif
						}
					}
				}
			}
			LIS_DEBUG_FUNC_OUT;
			return LIS_SUCCESS;
		}
	#endif

	#ifdef _OPENMP
	#pragma omp parallel private(i,j,jj,t,ri,rv)
	#endif
	{
		#ifdef _OPENMP
		#pragma omp for schedule(static,1)
		#endif
		for(p=0;p<nprocs;p++)
		{
			for(i=bptr[p];i<bptr[p+1];i++)
			{
				jj = bindex[i];
				y[i] = (rptr==NULL || rindex[rptr[jj]]==i) ? b[jj] : 0.0;
			}
			for(i=bptr[p];i<bptr[p+1];i++)
			{
				t  = conj(diag[i])*y[i];
				y[i] = t;
				ri = U->index[i];
				rv = U->value[i];
				for(j=0,jj=U->nnz[i];j<jj;j++)
				{
					y[ri[j]] -= conj(rv[j]) * t;
				}
			}
			for(i=bptr[p+1]-1;i>=bptr[p];i--)
			{
				t  = y[i];
				if( rptr==NULL ) x[bindex[i]] = t;
				ri = L->index[i];
				rv = L->value[i];
				for(j=0,jj=L->nnz[i];j<jj;j++)
				{
					y[ri[j]] -= conj(rv[j]) * t;
				}
			}
		}
		if( rptr!=NULL )
		{
			#ifdef _OPENMP
			#pragma omp for
			#endif
			for(i=0;i<n;i++)
			{
				t = 0.0;
				for(j=rptr[i];j<rptr[i+1];j++)
				{
					t += y[rindex[j]];
				}
				x[i] = t;
			}
		}
	}

	LIS_DEBUG_FUNC_OUT;
	return LIS_SUCCESS;
}
