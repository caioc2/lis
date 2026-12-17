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

#ifdef HAVE_CONFIG_H
	#include "lis_config.h"
#else
#ifdef HAVE_CONFIG_WIN_H
	#include "lis_config_win.h"
#endif
#endif

#include <stdio.h>
#include <stdlib.h>
#ifdef HAVE_MALLOC_H
        #include <malloc.h>
#endif
#include <string.h>
#include <math.h>
#ifdef USE_SSE2
	#include <emmintrin.h>
#endif
#ifdef _OPENMP
	#include <omp.h>
#endif
#ifdef USE_MPI
	#include <mpi.h>
#endif
#include "lislib.h"

void lis_matvec_csr(LIS_MATRIX A, LIS_SCALAR x[], LIS_SCALAR y[])
{
	LIS_INT	i,j;
	LIS_INT	n;
	LIS_INT	is,ie;
	LIS_INT	j0;
	LIS_INT	*jj0;
	LIS_SCALAR *vv0;
	LIS_SCALAR t0;

	n     = A->n;
	if( A->is_splited )
	{
		#ifdef _OPENMP
		#pragma omp parallel for private(i,j,is,ie,j0,t0)
		#endif
		for(i=0;i<n;i++)
		{
			t0  = A->D->value[i]*x[i];

			is = A->L->ptr[i];
			ie = A->L->ptr[i+1];
			for(j=is;j<ie-0;j+=1)
			{
				j0  = A->L->index[j+0];
				t0 += A->L->value[j+ 0]*x[j0];
			}
			is = A->U->ptr[i];
			ie = A->U->ptr[i+1];
			for(j=is;j<ie-0;j+=1)
			{
				j0  = A->U->index[j+0];
				t0 += A->U->value[j+ 0]*x[j0];
			}
			y[i] = t0;
		}
	}
	else
	{
		jj0 = A->index;
		vv0 = A->value;
		#ifdef _OPENMP
		#pragma omp parallel for private(i,j,is,ie,j0,t0)
		#endif
		for(i=0;i<n;i++)
		{
			t0  = 0;

			is = A->ptr[i];
			ie = A->ptr[i+1];
			for(j=is;j<ie-0;j+=1)
			{
				j0 = jj0[j+0];
				t0 += vv0[j+ 0]*x[j0];
			}
			y[i] = t0;
		}
	}
}

/* y = A^H * x.
   With OpenMP the rows are split into nprocs contiguous parts; part k owns
   the entries of y with the same indices as its rows (the last part also owns
   the ghost entries n..np-1). Part k adds the terms of its rows whose column
   it owns straight into y, and the other terms into two private windows that
   cover the columns its rows touch below and above its own range. After a
   barrier, each part adds to its entries of y the windows of the other parts
   that overlap them. There are no atomic updates, the result does not depend
   on the thread timing, and the work space is the sum of the window sizes:
   about the bandwidth of the matrix for each part, and never more than the
   n*nprocs used before. The windows depend only on the structure of A and are
   kept in A->mvh_cache between calls. */
#ifdef _OPENMP
/* Window plan for any transposed product y = M^T x whose rows are split into
   nprocs contiguous parts: part k owns y[ys[k]..ys[k+1]-1] and its rows touch
   the columns lo[k]..hi[k]. Also used by the quad product and by
   lis_matvec_ilu. */
LIS_MATVECH_CACHE *lis_matvech_cache_create(LIS_INT n, LIS_INT np, LIS_INT nprocs)
{
	LIS_MATVECH_CACHE *c;
	LIS_INT k,is,ie;

	c = (LIS_MATVECH_CACHE *)lis_malloc(sizeof(LIS_MATVECH_CACHE),"lis_matvech_cache_create::c");
	if( c==NULL ) return NULL;
	memset(c,0,sizeof(LIS_MATVECH_CACHE));
	c->ys   = (LIS_INT *)lis_malloc((nprocs+1)*sizeof(LIS_INT),"lis_matvech_cache_create::ys");
	c->lo   = (LIS_INT *)lis_malloc(nprocs*sizeof(LIS_INT),"lis_matvech_cache_create::lo");
	c->hi   = (LIS_INT *)lis_malloc(nprocs*sizeof(LIS_INT),"lis_matvech_cache_create::hi");
	c->offl = (LIS_INT *)lis_malloc(nprocs*sizeof(LIS_INT),"lis_matvech_cache_create::offl");
	c->offr = (LIS_INT *)lis_malloc(nprocs*sizeof(LIS_INT),"lis_matvech_cache_create::offr");
	if( !c->ys || !c->lo || !c->hi || !c->offl || !c->offr )
	{
		lis_matvech_cache_destroy(c);
		return NULL;
	}
	for(k=0;k<nprocs;k++)
	{
		LIS_GET_ISIE(k,nprocs,n,is,ie);
		c->ys[k] = is;
	}
	c->ys[nprocs] = np;
	for(k=0;k<nprocs;k++)
	{
		c->lo[k] = c->ys[k];
		c->hi[k] = c->ys[k+1]-1;
	}
	c->nprocs = nprocs;
	c->n      = n;
	c->np     = np;
	return c;
}

/* Lays out the windows once lo/hi are known and allocates them; quad also
   allocates the low parts. */
LIS_INT lis_matvech_cache_alloc(LIS_MATVECH_CACHE *c, LIS_INT quad)
{
	LIS_INT k,len;

	if( c->w==NULL )
	{
		len = 0;
		for(k=0;k<c->nprocs;k++)
		{
			c->offl[k] = len;
			len += c->ys[k] - c->lo[k];
			c->offr[k] = len;
			len += c->hi[k] - c->ys[k+1] + 1;
		}
		c->len = len;
		c->w = (LIS_SCALAR *)lis_malloc((len>0 ? len : 1)*sizeof(LIS_SCALAR),"lis_matvech_cache_alloc::w");
		if( c->w==NULL ) return LIS_OUT_OF_MEMORY;
	}
	if( quad && c->wl==NULL )
	{
		c->wl = (LIS_SCALAR *)lis_malloc((c->len>0 ? c->len : 1)*sizeof(LIS_SCALAR),"lis_matvech_cache_alloc::wl");
		if( c->wl==NULL ) return LIS_OUT_OF_MEMORY;
	}
	return LIS_SUCCESS;
}

void lis_matvech_cache_destroy(LIS_MATVECH_CACHE *c)
{
	if( c==NULL ) return;
	if( c->ys )   lis_free(c->ys);
	if( c->lo )   lis_free(c->lo);
	if( c->hi )   lis_free(c->hi);
	if( c->offl ) lis_free(c->offl);
	if( c->offr ) lis_free(c->offr);
	if( c->w )    lis_free(c->w);
	if( c->wl )   lis_free(c->wl);
	lis_free(c);
}

/* Clears the windows of part k */
void lis_matvech_cache_zero(LIS_MATVECH_CACHE *c, LIS_INT k, LIS_INT quad)
{
	LIS_INT i,is,ie;

	is = c->offl[k];
	ie = c->offr[k] + c->hi[k] - c->ys[k+1] + 1;
	for(i=is;i<ie;i++) c->w[i] = 0.0;
	if( quad )
	{
		for(i=is;i<ie;i++) c->wl[i] = 0.0;
	}
}

/* Adds to the entries of y owned by part k the windows of the other parts
   that overlap them. yl!=NULL: quad, (y,yl) += (w,wl). */
void lis_matvech_cache_reduce(LIS_MATVECH_CACHE *c, LIS_INT k, LIS_SCALAR *y, LIS_SCALAR *yl)
{
	LIS_INT i,s,t,a,b,o,ys,ye;
	LIS_QUAD_DECLAR;

	ys = c->ys[k];
	ye = c->ys[k+1];
	for(s=0;s<c->nprocs;s++)
	{
		if( s==k ) continue;
		for(t=0;t<2;t++)
		{
			if( t==0 )
			{
				/* left window of part s: columns lo[s]..ys[s]-1 */
				a = c->lo[s]>ys ? c->lo[s] : ys;
				b = c->ys[s]<ye ? c->ys[s] : ye;
				o = c->offl[s] - c->lo[s];
			}
			else
			{
				/* right window of part s: columns ys[s+1]..hi[s] */
				a = c->ys[s+1]>ys ? c->ys[s+1] : ys;
				b = c->hi[s]+1<ye ? c->hi[s]+1 : ye;
				o = c->offr[s] - c->ys[s+1];
			}
			if( yl==NULL )
			{
				for(i=a;i<b;i++) y[i] += c->w[o+i];
			}
			#ifdef USE_QUAD_PRECISION
			else
			{
				for(i=a;i<b;i++)
				{
					#ifndef USE_SSE2
						LIS_QUAD_ADD(y[i],yl[i],y[i],yl[i],c->w[o+i],c->wl[o+i]);
					#else
						LIS_QUAD_ADD_SSE2(y[i],yl[i],y[i],yl[i],c->w[o+i],c->wl[o+i]);
					#endif
				}
			}
			#endif
		}
	}
}

void lis_matvech_csr_cache_free(LIS_MATRIX A)
{
	LIS_MATVECH_CACHE *c;

	if( A==NULL || A->mvh_cache==NULL ) return;
	c = (LIS_MATVECH_CACHE *)A->mvh_cache;
	/* A struct copied with lis_matrix_copy_struct may point to the cache of
	   another matrix: only the owner frees it */
	if( c->owner==(void *)A ) lis_matvech_cache_destroy(c);
	A->mvh_cache = NULL;
}

/* Windows of A, built on first use and kept in A->mvh_cache. NULL if out of
   memory. */
LIS_MATVECH_CACHE *lis_matvech_csr_cache(LIS_MATRIX A, LIS_INT nprocs, LIS_INT quad)
{
	LIS_MATVECH_CACHE *c;
	LIS_INT k,i,j,n,np,nnz,*index,*index2;

	n   = A->n;
	np  = A->np;
	nnz = A->is_splited ? A->L->nnz + A->U->nnz : A->nnz;
	index  = A->is_splited ? A->L->index : A->index;
	index2 = A->is_splited ? A->U->index : NULL;

	c = (LIS_MATVECH_CACHE *)A->mvh_cache;
	if( c!=NULL && c->owner==(void *)A && c->nprocs==nprocs && c->n==n && c->np==np &&
	    c->nnz==nnz && c->is_splited==A->is_splited && c->index==(void *)index && c->index2==(void *)index2 )
	{
		return lis_matvech_cache_alloc(c,quad)==LIS_SUCCESS ? c : NULL;
	}
	lis_matvech_csr_cache_free(A);

	c = lis_matvech_cache_create(n,np,nprocs);
	if( c==NULL ) return NULL;

	#pragma omp parallel for private(k,i,j)
	for(k=0;k<nprocs;k++)
	{
		LIS_INT lo,hi,ie,p;
		LIS_INT *ptr,*ind;
		lo = c->lo[k];
		hi = c->hi[k];
		ie = c->ys[k+1]<n ? c->ys[k+1] : n;
		for(p=0;p<(A->is_splited ? 2 : 1);p++)
		{
			ptr = A->is_splited ? (p==0 ? A->L->ptr : A->U->ptr) : A->ptr;
			ind = A->is_splited ? (p==0 ? A->L->index : A->U->index) : A->index;
			for(i=c->ys[k];i<ie;i++)
			{
				for(j=ptr[i];j<ptr[i+1];j++)
				{
					if( ind[j]<lo ) lo = ind[j];
					if( ind[j]>hi ) hi = ind[j];
				}
			}
		}
		c->lo[k] = lo;
		c->hi[k] = hi;
	}
	if( lis_matvech_cache_alloc(c,quad)!=LIS_SUCCESS )
	{
		lis_matvech_cache_destroy(c);
		return NULL;
	}
	c->owner = (void *)A; c->nnz = nnz;
	c->is_splited = A->is_splited; c->index = (void *)index; c->index2 = (void *)index2;
	A->mvh_cache = c;
	return c;
}

/* Adds the terms of rows is..ie-1 of one CSR part into y (owned columns
   ys..ye-1) or into the left (columns lo..ys-1) and right (ye..) windows. */
static void lis_matvech_csr_part(LIS_INT is, LIS_INT ie, LIS_INT ys, LIS_INT ye, LIS_INT lo,
                                 LIS_INT *ptr, LIS_INT *index, LIS_SCALAR *value,
                                 LIS_SCALAR x[], LIS_SCALAR y[], LIS_SCALAR *wl, LIS_SCALAR *wr)
{
	LIS_INT i,j,jj;
	LIS_SCALAR t;

	for(i=is;i<ie;i++)
	{
		t = x[i];
		for(j=ptr[i];j<ptr[i+1];j++)
		{
			jj = index[j];
			if( jj<ys )       wl[jj-lo] += conj(value[j]) * t;
			else if( jj<ye )  y[jj]     += conj(value[j]) * t;
			else              wr[jj-ye] += conj(value[j]) * t;
		}
	}
}
#else
void lis_matvech_csr_cache_free(LIS_MATRIX A)
{
	if( A ) A->mvh_cache = NULL;
}
#endif

/* One part of y = A*x and yt = A^H*xt in a single pass over the rows is..ie-1
   of A. The row product goes to y[i], which starts at its current value (0, or
   D*x for a split matrix), so the sums are the ones of lis_matvec_csr. The
   column terms go to yt (owned columns ys..ye-1) or to the left (lo..ys-1) and
   right (ye..) windows, as in lis_matvech_csr_part. */
static void lis_matvec_matvech_csr_part(LIS_INT is, LIS_INT ie, LIS_INT ys, LIS_INT ye, LIS_INT lo,
                                        LIS_INT *ptr, LIS_INT *index, LIS_SCALAR *value,
                                        LIS_SCALAR x[], LIS_SCALAR y[], LIS_SCALAR xt[], LIS_SCALAR yt[],
                                        LIS_SCALAR *wl, LIS_SCALAR *wr)
{
	LIS_INT i,j,jj;
	LIS_SCALAR a,t,s;

	for(i=is;i<ie;i++)
	{
		t = y[i];
		s = xt[i];
		for(j=ptr[i];j<ptr[i+1];j++)
		{
			jj = index[j];
			a  = value[j];
			t += a * x[jj];
			if( jj<ys )       wl[jj-lo] += conj(a) * s;
			else if( jj<ye )  yt[jj]    += conj(a) * s;
			else              wr[jj-ye] += conj(a) * s;
		}
		y[i] = t;
	}
}

/* y = A*x and yt = A^H*xt reading A once. The results are the ones of
   lis_matvec_csr and lis_matvech_csr. x, xt, y and yt must be different
   arrays. */
LIS_INT lis_matvec_matvech_csr(LIS_MATRIX A, LIS_SCALAR x[], LIS_SCALAR y[], LIS_SCALAR xt[], LIS_SCALAR yt[])
{
	LIS_INT i,n,np;
	#ifdef _OPENMP
		LIS_INT k,nprocs;
		LIS_MATVECH_CACHE *c;
	#endif

	n  = A->n;
	np = A->np;

	#ifdef _OPENMP
	nprocs = omp_get_max_threads();
	c = lis_matvech_csr_cache(A,nprocs,0);
	if( c!=NULL )
	{
		#pragma omp parallel private(i,k)
		{
			#pragma omp for schedule(static,1)
			for(k=0;k<nprocs;k++)
			{
				LIS_INT ys = c->ys[k], ye = c->ys[k+1], ie = ye<n ? ye : n;
				LIS_SCALAR *wl = &c->w[c->offl[k]], *wr = &c->w[c->offr[k]];
				lis_matvech_cache_zero(c,k,0);
				if( A->is_splited )
				{
					for(i=ys;i<ie;i++) y[i] = A->D->value[i] * x[i];
					for(i=ys;i<ye;i++) yt[i] = conj(A->D->value[i]) * xt[i];
					lis_matvec_matvech_csr_part(ys,ie,ys,ye,c->lo[k],A->L->ptr,A->L->index,A->L->value,x,y,xt,yt,wl,wr);
					lis_matvec_matvech_csr_part(ys,ie,ys,ye,c->lo[k],A->U->ptr,A->U->index,A->U->value,x,y,xt,yt,wl,wr);
				}
				else
				{
					for(i=ys;i<ie;i++) y[i] = 0.0;
					for(i=ys;i<ye;i++) yt[i] = 0.0;
					lis_matvec_matvech_csr_part(ys,ie,ys,ye,c->lo[k],A->ptr,A->index,A->value,x,y,xt,yt,wl,wr);
				}
			}
			/* implicit barrier: all windows are complete */
			#pragma omp for schedule(static,1)
			for(k=0;k<nprocs;k++)
			{
				lis_matvech_cache_reduce(c,k,yt,NULL);
			}
		}
		return LIS_SUCCESS;
	}
	/* Out of memory for the windows: one serial part */
	#endif

	/* One part that owns all of yt: no windows */
	if( A->is_splited )
	{
		for(i=0;i<n;i++)  y[i] = A->D->value[i] * x[i];
		for(i=0;i<np;i++) yt[i] = conj(A->D->value[i]) * xt[i];
		lis_matvec_matvech_csr_part(0,n,0,np,0,A->L->ptr,A->L->index,A->L->value,x,y,xt,yt,NULL,NULL);
		lis_matvec_matvech_csr_part(0,n,0,np,0,A->U->ptr,A->U->index,A->U->value,x,y,xt,yt,NULL,NULL);
	}
	else
	{
		for(i=0;i<n;i++)  y[i] = 0.0;
		for(i=0;i<np;i++) yt[i] = 0.0;
		lis_matvec_matvech_csr_part(0,n,0,np,0,A->ptr,A->index,A->value,x,y,xt,yt,NULL,NULL);
	}
	return LIS_SUCCESS;
}

void lis_matvech_csr(LIS_MATRIX A, LIS_SCALAR x[], LIS_SCALAR y[])
{
	LIS_INT i,j,js,je,jj;
	LIS_INT n,np;
	LIS_SCALAR t;
	#ifdef _OPENMP
		LIS_INT k,nprocs;
		LIS_MATVECH_CACHE *c;
	#endif

	n    = A->n;
	np   = A->np;

	#ifdef _OPENMP
	nprocs = omp_get_max_threads();
	c = lis_matvech_csr_cache(A,nprocs,0);
	if( c!=NULL )
	{
		/* The loops over the parts give the same result for any team size */
		#pragma omp parallel private(i,k)
		{
			#pragma omp for schedule(static,1)
			for(k=0;k<nprocs;k++)
			{
				LIS_INT ys = c->ys[k], ye = c->ys[k+1], ie = ye<n ? ye : n;
				LIS_SCALAR *wl = &c->w[c->offl[k]], *wr = &c->w[c->offr[k]];
				lis_matvech_cache_zero(c,k,0);
				if( A->is_splited )
				{
					for(i=ys;i<ye;i++) y[i] = conj(A->D->value[i]) * x[i];
					lis_matvech_csr_part(ys,ie,ys,ye,c->lo[k],A->L->ptr,A->L->index,A->L->value,x,y,wl,wr);
					lis_matvech_csr_part(ys,ie,ys,ye,c->lo[k],A->U->ptr,A->U->index,A->U->value,x,y,wl,wr);
				}
				else
				{
					for(i=ys;i<ye;i++) y[i] = 0.0;
					lis_matvech_csr_part(ys,ie,ys,ye,c->lo[k],A->ptr,A->index,A->value,x,y,wl,wr);
				}
			}
			/* implicit barrier: all windows are complete */
			#pragma omp for schedule(static,1)
			for(k=0;k<nprocs;k++)
			{
				lis_matvech_cache_reduce(c,k,y,NULL);
			}
		}
		return;
	}
	/* Out of memory for the windows: fall through to the serial product */
	#endif

	if( A->is_splited )
	{
		for(i=0; i<np; i++)
		{
			y[i] = conj(A->D->value[i]) * x[i];
		}
		for(i=0; i<n; i++)
		{
			js = A->L->ptr[i];
			je = A->L->ptr[i+1];
			t = x[i];
			for(j=js;j<je;j++)
			{
				jj  = A->L->index[j];
				y[jj] += conj(A->L->value[j]) * t;
			}
		}
		for(i=0; i<n; i++)
		{
			js = A->U->ptr[i];
			je = A->U->ptr[i+1];
			t = x[i];
			for(j=js;j<je;j++)
			{
				jj  = A->U->index[j];
				y[jj] += conj(A->U->value[j]) * t;
			}
		}
	}
	else
	{
		for(i=0; i<np; i++)
		{
			y[i] = 0.0;
		}
		for(i=0; i<n; i++)
		{
			js = A->ptr[i];
			je = A->ptr[i+1];
			t = x[i];
			for(j=js;j<je;j++)
			{
				jj  = A->index[j];
				y[jj] += conj(A->value[j]) * t;
			}
		}
	}
}


