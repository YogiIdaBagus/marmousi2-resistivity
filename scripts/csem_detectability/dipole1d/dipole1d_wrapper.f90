module dipole1d_wrapper
    use dipole1d
    implicit none
    
    private
    public :: comp_dipole1d_wrap, initialize_wrapper
    
contains

    subroutine initialize_wrapper(nlay, nrx, compute_derivatives)
        !f2py intent(in) nlay, nrx, compute_derivatives
        integer, intent(in) :: nlay, nrx
        logical, intent(in) :: compute_derivatives
        
        ! Initialize module variables
        nlay1D = nlay
        n1D = nrx
        linversion = compute_derivatives
        
        ! Allocate module arrays
        if (allocated(sig1D)) deallocate(sig1D)
        if (allocated(zlay1D)) deallocate(zlay1D)
        if (allocated(x1D)) deallocate(x1D)
        if (allocated(y1D)) deallocate(y1D)
        if (allocated(z1D)) deallocate(z1D)
        if (allocated(ex1D)) deallocate(ex1D)
        if (allocated(ey1D)) deallocate(ey1D)
        if (allocated(jz1D)) deallocate(jz1D)
        if (allocated(bx1D)) deallocate(bx1D)
        if (allocated(by1D)) deallocate(by1D)
        if (allocated(bz1D)) deallocate(bz1D)
        
        allocate(sig1D(nlay), zlay1D(nlay))
        allocate(x1D(nrx), y1D(nrx), z1D(nrx))
        allocate(ex1D(nrx), ey1D(nrx), jz1D(nrx))
        allocate(bx1D(nrx), by1D(nrx), bz1D(nrx))
        
        if (compute_derivatives) then
            if (allocated(dexdsig)) deallocate(dexdsig)
            if (allocated(deydsig)) deallocate(deydsig)
            if (allocated(djzdsig)) deallocate(djzdsig)
            if (allocated(dbxdsig)) deallocate(dbxdsig)
            if (allocated(dbydsig)) deallocate(dbydsig)
            if (allocated(dbzdsig)) deallocate(dbzdsig)
            
            allocate(dexdsig(nrx,nlay), deydsig(nrx,nlay), djzdsig(nrx,nlay))
            allocate(dbxdsig(nrx,nlay), dbydsig(nrx,nlay), dbzdsig(nrx,nlay))
        endif
        
        ! Call the dipole1d initialization
        call init_defaults_Dipole1D()
        
    end subroutine initialize_wrapper

    subroutine comp_dipole1d_wrap(nlay, sig, zlay, nrx, x, y, z, &
                                 xtx, ytx, ztx, azimuth, dip, freq, &
                                 compute_derivatives, ht_method, use_spline, use_bval, valsdm1D, &
                                 ex, ey, jz, bx, by, bz) 
        !f2py intent(in) nlay, sig, zlay, nrx, x, y, z, xtx, ytx, ztx, azimuth, dip, freq
        !f2py intent(in) compute_derivatives, ht_method, use_spline
        !f2py intent(out) ex, ey, jz, bx, by, bz
        !f2py depend(nlay) sig, zlay
        !f2py depend(nrx) x, y, z, ex, ey, jz, bx, by, bz
        
        integer, intent(in) :: nlay, nrx
        logical, intent(in) :: compute_derivatives, use_spline, use_bval
        character(len=*), intent(in) :: ht_method
        real(8), intent(in) :: sig(nlay), zlay(nlay)
        real(8), intent(in) :: x(nrx), y(nrx), z(nrx)
        real(8), intent(in) :: xtx, ytx, ztx, azimuth, dip, freq, valsdm1D
        complex(8), intent(out) :: ex(nrx), ey(nrx), jz(nrx)
        complex(8), intent(out) :: bx(nrx), by(nrx), bz(nrx)
        
        ! Copy input data to module variables
        sig1D = sig
        zlay1D = zlay
        x1D = x
        y1D = y
        z1D = z
        
        ! Set transmitter parameters
        xTx1D = xtx
        yTx1D = ytx
        zTx1D = ztx
        azimuthTx1D = azimuth
        dipTx1D = dip
        fTx1D = freq
        sdm1D = valsdm1D
        
        ! Set computation options
        HTmethod1D = ht_method
        lUseSpline1D = use_spline
        linversion = compute_derivatives
        lbcomp = use_bval
        
        ! Perform computation
        call comp_dipole1D
        
        ! Copy results back
        ex = ex1D
        ey = ey1D
        jz = jz1D
        bx = bx1D
        by = by1D
        bz = bz1D
        
    end subroutine comp_dipole1d_wrap

end module dipole1d_wrapper
