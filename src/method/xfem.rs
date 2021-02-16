//=============================================================================
//
//   Copyright (C) 2020 All rights reserved.
//
//   Filename:		xfem.rs
//
//   Author: Wang Zhecheng - wangzhecheng@yeah.net
//
//   Date: 2020-10-29 23:32
//
//   Last Editors: Wang Zhecheng - wangzhecheng@yeah.net
//
//   Last modified:	2020-10-30 13:54
//
//   Description:
//
//=============================================================================
use crate::dimension::DimType;
use crate::util::HasName;
use std::marker::PhantomData;

#[derive(Debug)]
pub struct Xfem<DT: DimType> {
    _marker: PhantomData<DT>,
}
default_dt_marker!(Xfem<DT: DimType>);
